#pragma once

#include <cmath>
#include <string>

#include "algebra.hpp"

namespace dacti::phy {
	// ----- physical constants ----------------------------------------------------
	static constexpr scalar KB = 1.380658e-23;    // Boltzmann constant


	// ----- Fluid: properties + EOS -----------------------------------------------
	struct Fluid {
		scalar Pr;       // Prandtl number
		scalar gamma;    // specific heat ratio
		scalar p_inf;    // stiffening pressure; zero for an ideal gas
		scalar R;        // specific gas constant
		scalar mass;     // molecule/atom mass       (dilute gas only)
		scalar sigma;    // molecule/atom diameter   (dilute gas only)
		scalar visc0;    // reference/tabulated dynamic viscosity
		scalar cond0;    // reference/tabulated conductivity

		// ----- the equation of state, chosen by make_fluid -----------------------
		scalar (*density_fn)(const Fluid &f, const scalar p, const scalar T);
		scalar (*pressure_fn1)(const Fluid &f, const scalar rho_e);
		scalar (*pressure_fn2)(const Fluid &f, const scalar rho, const scalar T);
		scalar (*enthalpy_fn)(const Fluid &f, const scalar p);
		scalar (*temperature_fn)(const Fluid &f, const scalar rho, const scalar p);
		scalar (*sound_speed_fn)(const Fluid &f, const scalar rho, const scalar p);
		scalar (*internal_energy_fn)(const Fluid &f, const scalar p);
		scalar (*heat_capacity_fn)(const Fluid &f);
		scalar (*temperature_gradient_fn)(const Fluid &f, const scalar rho, const scalar p, const scalar drho, const scalar dp);

		// ----- transport, chosen by the fluid ------------------------------------
		scalar (*viscosity_fn)(const Fluid &f, const scalar T);

		// ----- universal ---------------------------------------------------------
		scalar cv() const { return R / (gamma - 1); }

		// only defined for a dilute gas, where mass and sigma mean something
		scalar mean_free_path(scalar rho) const { return mass / (SQRT2 * PI * sigma * sigma * rho); }

		scalar viscosity(scalar T) const { return viscosity_fn(*this, T); }
		scalar conductivity(scalar visc) const { return visc * heat_capacity() / Pr; }

		// ----- EOS dependent -----------------------------------------------------
		scalar density(const scalar p, const scalar T) const { return density_fn(*this, p, T); }
		scalar pressure(const scalar rho_e) const { return pressure_fn1(*this, rho_e); }
		scalar pressure(const scalar rho, const scalar T) const { return pressure_fn2(*this, rho, T); }
		scalar enthalpy(const scalar p) const { return enthalpy_fn(*this, p); }
		scalar temperature(const scalar rho, const scalar p) const { return temperature_fn(*this, rho, p); }
		scalar sound_speed(const scalar rho, const scalar p) const { return sound_speed_fn(*this, rho, p); }
		scalar internal_energy(const scalar p) const { return internal_energy_fn(*this, p); }
		scalar heat_capacity() const { return heat_capacity_fn(*this); }
		scalar temperature_gradient(const scalar rho, const scalar p, const scalar drho, const scalar dp) const {
			return temperature_gradient_fn(*this, rho, p, drho, dp);
		}
	};


	// ----- transport models: pointed by viscosity_fn -----------------------------
	// For diluted gas:
	// 		derived from mean free path length, hard sphere model
	// For liquid:
	// 		use properties come along the fluid, or possible tabulated data
	// -----------------------------------------------------------------------------
	namespace transport {
		// hard-sphere kinetic theory, from the molecular mass and diameter
		inline scalar kinetic(const Fluid &f, const scalar T) {
			return 5.0 / 16.0 * std::sqrt(f.R * T / PI) * f.mass / f.sigma / f.sigma;
		}
		// tabulated: one value, whatever the temperature
		inline scalar tabulated(const Fluid &f, const scalar) {
			return f.visc0;
		}
	}    // namespace transport


	// ----- fluid maker -----------------------------------------------------------
	Fluid make_fluid(const std::string &fluid_name, const std::string &eos_name);


	// ----- fluid data ------------------------------------------------------------
	// For dilute gas:
	// 		specify molecule mass, R follows
	// For liquid:
	// 		based on measurement, R is the value makes cv = R / (gamma - 1) reproduce
	// 		the tabulated heat capacity R = cp * (gamma - 1) / gamma
	// -----------------------------------------------------------------------------
	struct Argon {
		static constexpr scalar Pr    = 2.0 / 3.0;     // [-]
		static constexpr scalar mass  = 6.63e-26;      // [kg]
		static constexpr scalar gamma = 5.0 / 3.0;     // [-]
		static constexpr scalar sigma = 3.6284e-10;    // [m]
		static constexpr scalar p_inf = 0.0;           // [Pa]
		static constexpr scalar R     = KB / mass;     // [m^2/(s^2 K)]
	};

	struct Air {
		static constexpr scalar Pr    = 0.713;        // [-]
		static constexpr scalar mass  = 4.81e-26;     // [kg]
		static constexpr scalar gamma = 1.4;          // [-]
		static constexpr scalar sigma = 3.66e-10;     // [m]
		static constexpr scalar p_inf = 0.0;          // [Pa]
		static constexpr scalar R     = KB / mass;    // [m^2/(s^2 K)]
	};

	// Water as a stiffened gas. gamma and p_inf are the usual acoustic fit rather
	// than measured constants; cp, mu and Pr are at 20 degrees C.
	struct Water {
		static constexpr scalar Pr    = 7.0;                         // [-]
		static constexpr scalar gamma = 6.12;                        // [-]
		static constexpr scalar p_inf = 343.0e6;                     // [Pa]
		static constexpr scalar cp    = 4181.0;                      // [J/(kg K)]
		static constexpr scalar R     = cp * (gamma - 1) / gamma;    // [m^2/(s^2 K)]
		static constexpr scalar visc0 = 1.002e-3;                    // [Pa s]
	};
}    // namespace dacti::phy
