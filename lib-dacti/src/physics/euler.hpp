#pragma once

#include "fluid.hpp"
#include "variable.hpp"

namespace dacti::phy {
	// -----------------------------------------------------------------------------
	// Euler solution variables
	// 	U[0] 			: density/rho
	// 	U[1 ... ND]		: momentums/rho_u, rho_v, rho_w
	// 	U[ND+1]			: energy/rho_E
	// -----------------------------------------------------------------------------
	template<int ND>
	struct EulerSolution : Variable<ND + 2> {
		// ----- inherit constructors and arithmetic operators ------
		using Variable<ND + 2>::Variable;
		EulerSolution(const Variable<ND + 2> &v) :
		    Variable<ND + 2>(v) {}
		// ----- named access to solution variable ------------------
		scalar &rho() noexcept { return (*this)[0]; }
		scalar rho() const noexcept { return (*this)[0]; }
		scalar &rho_u(int i) noexcept { return (*this)[1 + i]; }
		scalar rho_u(int i) const noexcept { return (*this)[1 + i]; }
		scalar &rho_E() noexcept { return (*this)[ND + 1]; }
		scalar rho_E() const noexcept { return (*this)[ND + 1]; }
	};

	// -----------------------------------------------------------------------------
	// Euler primitive variables
	// 	W[0] 			: rho
	// 	W[1 ... ND]		: velocities
	// 	W[ND+1]			: pressure
	// -----------------------------------------------------------------------------
	template<int ND>
	struct EulerPrimitive : Variable<ND + 2> {
		// ----- inherit constructors and arithmetic operators ------
		using Variable<ND + 2>::Variable;
		EulerPrimitive(const Variable<ND + 2> &v) :
		    Variable<ND + 2>(v) {}
		// ----- build from named values -----------------------------
		static EulerPrimitive make(scalar rho, const vect<ND> &u, scalar p) noexcept {
			EulerPrimitive W{};
			W.rho() = rho;
			for (int i = 0; i < ND; i++) W.u(i) = u[i];
			W.p() = p;
			return W;
		}
		// ----- named access to solution variable ------------------
		scalar &rho() noexcept { return (*this)[0]; }
		scalar rho() const noexcept { return (*this)[0]; }
		scalar &u(int i) noexcept { return (*this)[1 + i]; }
		scalar u(int i) const noexcept { return (*this)[1 + i]; }
		scalar &p() noexcept { return (*this)[ND + 1]; }
		scalar p() const noexcept { return (*this)[ND + 1]; }
		vect<ND> u() const {
			vect<ND> res;
			for (int i = 0; i < ND; i++) res[i] = (*this)[1 + i];
			return res;
		}
	};

	// -----------------------------------------------------------------------------
	// Euler gradients of primitive variables
	// 	dW(dim, 0) 			: d rho / d x_dim
	// 	dW(dim, 1 ... ND)	: d velocities / d x_dim
	// 	dW(dim, ND+1)		: d pressure / d x_dim
	// -----------------------------------------------------------------------------
	template<int ND>
	struct EulerGradient : Gradient<ND + 2, ND> {
		// ----- named access to gradient variable -----
		scalar &rho(int dim) noexcept { return (*this)[dim][0]; }
		scalar rho(int dim) const noexcept { return (*this)[dim][0]; }
		scalar &u(int dim, int i) noexcept { return (*this)[dim][1 + i]; }
		scalar u(int dim, int i) const noexcept { return (*this)[dim][1 + i]; }
		scalar &p(int dim) noexcept { return (*this)[dim][1 + ND]; }
		scalar p(int dim) const noexcept { return (*this)[dim][1 + ND]; }
		vect<ND> u(int dim) const {
			vect<ND> res;
			for (int i = 0; i < ND; i++) res[i] = (*this)[dim][1 + i];
			return res;
		}
	};

	template<int _ND>
	struct Euler {
		static constexpr int ND = _ND;        // num of spatial dimensions
		static constexpr int NE = _ND + 2;    // num of equations

		using solu_t = EulerSolution<ND>;
		using prim_t = EulerPrimitive<ND>;
		using grad_t = EulerGradient<ND>;
		using matr_t = std::array<solu_t, NE>;
		using vect_t = vect<ND>;

		Fluid fluid;

		explicit Euler(const Fluid &fluid) :
		    fluid(fluid) {}

		prim_t to_primitive(const solu_t &U) const {
			prim_t W;
			scalar u2 = 0;

			W.rho() = U.rho();
			for (int i = 0; i < _ND; i++) {
				W.u(i)  = U.rho_u(i) / U.rho();
				u2     += W.u(i) * W.u(i);
			}
			W.p() = fluid.pressure(U.rho_E() - 0.5 * U.rho() * u2);
			return W;
		}

		solu_t to_solution(const prim_t &W) const {
			solu_t U;
			scalar u2 = 0;

			U.rho() = W.rho();
			for (int i = 0; i < _ND; i++) {
				U.rho_u(i)  = W.rho() * W.u(i);
				u2         += W.u(i) * W.u(i);
			}
			U.rho_E() = 0.5 * W.rho() * u2 + fluid.internal_energy(W.p());

			return U;
		}

		solu_t convective_flux(const prim_t &W, int dim) const {
			solu_t F;
			scalar un = W.u(dim);
			scalar u2 = 0.0;

			F.rho() = W.rho() * un;
			for (int i = 0; i < _ND; i++) {
				F.rho_u(i)  = W.rho() * W.u(i) * un + (i == dim ? W.p() : 0.0);
				u2         += W.u(i) * W.u(i);
			}
			F.rho_E() = un * (fluid.enthalpy(W.p()) + 0.5 * W.rho() * u2);

			return F;
		}

		matr_t coefficient_matrix(const prim_t &W, int dim) const {
			matr_t A;
			scalar c = fluid.sound_speed(W.rho(), W.p());
			int in   = 1 + dim;    // normal component index

			for (int i = 0; i < NE; i++) {
				for (int j = 0; j < NE; j++)
					A[i][j] = (i == j) ? W.u(dim) : 0.0;
			}

			A[0][in]      = W.rho();
			A[NE - 1][in] = W.rho() * c * c;
			A[in][NE - 1] = 1.0 / W.rho();

			return A;
		}

		// ----- solver access, so that fluid is unreached -------------------------
		scalar sound_speed(const prim_t &W) const { return fluid.sound_speed(W.rho(), W.p()); }
		scalar temperature(const prim_t &W) const { return fluid.temperature(W.rho(), W.p()); }
		scalar density(scalar p, scalar T) const { return fluid.density(p, T); }

		// ----- does e.o.s allow the reconstructed face state? --------------------
		bool admissible(const prim_t &W) const noexcept {
			return W.rho() > 0.0 && W.p() > 0.0;
		}

		// ----- For HLLC solver: wave speeds --------------------------------------
		struct HLLCSpeeds {
			scalar SL, SR, Ss;    // 3 wave speeds required by HLLC
			bool upwind_left;     // SL >= 0: all waves travel right, take WL
			bool upwind_right;    // SR <= 0: all waves travel left, take WR

			static HLLCSpeeds from(const Euler &eq, const prim_t &WL,
			                       const prim_t &WR, int dim) noexcept {
				const scalar rhoL = WL.rho(), uL = WL.u(dim), pL = WL.p();
				const scalar rhoR = WR.rho(), uR = WR.u(dim), pR = WR.p();
				const scalar cL = eq.sound_speed(WL);
				const scalar cR = eq.sound_speed(WR);

				/// TODO: could use Roe average
				const scalar u  = 0.5 * (uL + uR);
				const scalar c  = 0.5 * (cL + cR);
				const scalar SL = std::min(uL - cL, u - c);
				const scalar SR = std::max(uR + cR, u + c);

				if (SL >= 0.0) return {SL, SR, uL, true, false};
				if (SR <= 0.0) return {SL, SR, uR, false, true};

				const scalar Ss = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)) /
				                  (rhoL * (SL - uL) - rhoR * (SR - uR));
				return {SL, SR, Ss, false, false};
			}
		};

		// ----- For HLLC solver: middle (star) states -----------------------------
		prim_t star_state(const prim_t &W, scalar S, scalar Ss, int dim) const {
			const scalar un = W.u(dim);

			prim_t Wm;
			Wm.rho() = W.rho() * (S - un) / (S - Ss);
			for (int i = 0; i < ND; i++)
				Wm.u(i) = (i == dim) ? Ss : W.u(i);
			Wm.p() = W.p() + W.rho() * (S - un) * (Ss - un);
			return Wm;
		}

		scalar max_wave_speed(const prim_t &W, int dim) const {
			return std::abs(W.u(dim)) + fluid.sound_speed(W.rho(), W.p());
		}

		scalar min_wave_speed(const prim_t &W, int dim) const {
			return std::abs(W.u(dim)) - fluid.sound_speed(W.rho(), W.p());
		}

		// ----- for stability -----------------------------------------------------
		scalar time_step_size(const prim_t &W, scalar h) const {
			scalar max_speed = 0.0;
			for (int dim = 0; dim < ND; dim++)
				max_speed = std::max(max_speed, max_wave_speed(W, dim));
			return h / max_speed;
		}
	};
}    // namespace dacti::phy
