#pragma once

#include "euler.hpp"

namespace dacti::phy {

	template<int _ND>
	struct NavierStokes : Euler<_ND> {
		using Euler  = Euler<_ND>;
		using solu_t = Euler::solu_t;
		using prim_t = Euler::prim_t;
		using grad_t = Euler::grad_t;
		using matr_t = Euler::matr_t;
		using vect_t = Euler::vect_t;

		bool viscous_on = true;    // viscous and heat fluxes

		explicit NavierStokes(const Fluid &fluid) :
		    Euler(fluid) {}

		solu_t viscous_flux(const prim_t &W, const grad_t &dW, int dim) const noexcept {
			solu_t Fv{};
			if (!viscous_on) return Fv;

			const scalar T    = this->fluid.temperature(W.rho(), W.p());
			const scalar visc = this->fluid.viscosity(T);
			const scalar cond = this->fluid.conductivity(visc);

			scalar div_u = 0;
			for (int i = 0; i < _ND; ++i)
				div_u += dW.u(i, i);

			// stress tensor (j = dim) tau_{ij} =
			// visc * (d u_i/ d x_j + d u_j/d x_i - (2/3) delta_{ij} div_u)
			scalar visc_work = 0;
			for (int i = 0; i < _ND; ++i) {
				scalar tau = visc * (dW.u(dim, i) + dW.u(i, dim));
				if (i == dim)
					tau -= (2.0 / 3.0) * visc * div_u;
				Fv.rho_u(i)  = tau;
				visc_work   += tau * W.u(i);
			}

			// temperature gradient
			const scalar dT = this->fluid.temperature_gradient(W.rho(), W.p(), dW.rho(dim), dW.p(dim));

			Fv.rho_E() = visc_work + cond * dT;

			return Fv;
		}

		scalar time_step_size(const prim_t &W, scalar h) const {
			if (!viscous_on) return Euler::time_step_size(W, h);

			const scalar T    = this->fluid.temperature(W.rho(), W.p());
			const scalar visc = this->fluid.viscosity(T);

			const scalar dt_visc = W.rho() * h * h / visc / (2. * static_cast<scalar>(_ND));
			const scalar dt_conv = Euler::time_step_size(W, h);

			if (this->fluid.Pr < 1.0)
				return std::min(dt_conv, dt_visc * this->fluid.Pr);
			else
				return std::min(dt_conv, dt_visc);
		}
	};
}    // namespace dacti::phy
