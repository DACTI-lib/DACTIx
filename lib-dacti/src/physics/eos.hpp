#pragma once

#include <cmath>

#include "fluid.hpp"

namespace dacti::phy::eos {

	// ----- ideal gas -------------------------------------------------------------
	namespace ideal {
		inline scalar density(const Fluid &f, const scalar p, const scalar T) {
			return p / (f.R * T);
		}
		inline scalar pressure(const Fluid &f, const scalar rho_e) {
			return (f.gamma - 1) * rho_e;
		}
		inline scalar pressure(const Fluid &f, const scalar rho, const scalar T) {
			return rho * f.R * T;
		}
		inline scalar enthalpy(const Fluid &f, const scalar p) {
			return p / (f.gamma - 1) * f.gamma;
		}
		inline scalar temperature(const Fluid &f, const scalar rho, const scalar p) {
			if (rho == 0.0 || rho < MIN_VAL) return 0.0;
			return p / (rho * f.R);
		}
		inline scalar sound_speed(const Fluid &f, const scalar rho, const scalar p) {
			return std::sqrt(f.gamma * p / rho);
		}
		inline scalar internal_energy(const Fluid &f, const scalar p) {
			return p / (f.gamma - 1);
		}
		inline scalar heat_capacity(const Fluid &f) {
			return f.gamma / (f.gamma - 1) * f.R;
		}
		inline scalar temperature_gradient(const Fluid &f, const scalar rho, const scalar p, const scalar drho, const scalar dp) {
			if (rho == 0.0 || rho < MIN_VAL) return 0.0;
			return (dp - p / rho * drho) / (f.R * rho);
		}
	}    // namespace ideal

	// ----- stiffened gas: p + gamma*p_inf = (gamma - 1) * rho * e ----------------
	namespace stiff {
		inline scalar density(const Fluid &f, const scalar p, const scalar T) {
			return (p + f.p_inf) / (f.R * T);
		}
		inline scalar pressure(const Fluid &f, const scalar rho_e) {
			return (f.gamma - 1) * rho_e - f.gamma * f.p_inf;
		}
		inline scalar pressure(const Fluid &f, const scalar rho, const scalar T) {
			return rho * f.R * T - f.p_inf;
		}
		inline scalar enthalpy(const Fluid &f, const scalar p) {
			return f.gamma / (f.gamma - 1) * (p + f.p_inf);
		}
		inline scalar temperature(const Fluid &f, const scalar rho, const scalar p) {
			if (rho == 0.0 || rho < MIN_VAL) return 0.0;
			return (p + f.p_inf) / (rho * f.R);
		}
		inline scalar sound_speed(const Fluid &f, const scalar rho, const scalar p) {
			return std::sqrt(f.gamma * (p + f.p_inf) / rho);
		}
		inline scalar internal_energy(const Fluid &f, const scalar p) {
			return (p + f.gamma * f.p_inf) / (f.gamma - 1);
		}
		inline scalar heat_capacity(const Fluid &f) {
			return f.gamma / (f.gamma - 1) * f.R;
		}
		inline scalar temperature_gradient(const Fluid &f, const scalar rho, const scalar p, const scalar drho, const scalar dp) {
			if (rho == 0.0 || rho < MIN_VAL) return 0.0;
			return (dp - (p + f.p_inf) / rho * drho) / (f.R * rho);
		}
	}    // namespace stiff
}    // namespace dacti::phy::eos
