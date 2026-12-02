#include <stdexcept>
#include <string>

#include "fluid.hpp"
#include "eos.hpp"

namespace dacti::phy {
	// ----- build a fluid from a name and an equation of state --------------------
	Fluid make_fluid(const std::string &fluid_name, const std::string &eos_name) {
		Fluid f{};

		// ----- choose fluid -----------------------------
		// A dilute gas derives its transport from kinetic theory, so visc0 is left
		// for the reference pass at the end. A liquid brings its own, and has no
		// mean free path to derive anything from.
		bool kinetic = true;

		if (fluid_name == "Ar" || fluid_name == "argon") {
			f.Pr    = Argon::Pr;
			f.mass  = Argon::mass;
			f.gamma = Argon::gamma;
			f.sigma = Argon::sigma;
			f.p_inf = Argon::p_inf;
			f.R     = Argon::R;
		} else if (fluid_name == "air") {
			f.Pr    = Air::Pr;
			f.mass  = Air::mass;
			f.gamma = Air::gamma;
			f.sigma = Air::sigma;
			f.p_inf = Air::p_inf;
			f.R     = Air::R;
		} else if (fluid_name == "water") {
			f.Pr    = Water::Pr;
			f.gamma = Water::gamma;
			f.p_inf = Water::p_inf;
			f.R     = Water::R;
			f.visc0 = Water::visc0;
			kinetic = false;
		} else {
			throw std::runtime_error("Unknown fluid: " + fluid_name);
		}

		// --------------- choose eos ---------------
		if (eos_name == "ideal") {
			f.density_fn              = eos::ideal::density;
			f.pressure_fn1            = eos::ideal::pressure;
			f.pressure_fn2            = eos::ideal::pressure;
			f.enthalpy_fn             = eos::ideal::enthalpy;
			f.temperature_fn          = eos::ideal::temperature;
			f.sound_speed_fn          = eos::ideal::sound_speed;
			f.internal_energy_fn      = eos::ideal::internal_energy;
			f.heat_capacity_fn        = eos::ideal::heat_capacity;
			f.temperature_gradient_fn = eos::ideal::temperature_gradient;
		} else if (eos_name == "stiff" || eos_name == "stiffened") {
			f.density_fn              = eos::stiff::density;
			f.pressure_fn1            = eos::stiff::pressure;
			f.pressure_fn2            = eos::stiff::pressure;
			f.enthalpy_fn             = eos::stiff::enthalpy;
			f.temperature_fn          = eos::stiff::temperature;
			f.sound_speed_fn          = eos::stiff::sound_speed;
			f.internal_energy_fn      = eos::stiff::internal_energy;
			f.heat_capacity_fn        = eos::stiff::heat_capacity;
			f.temperature_gradient_fn = eos::stiff::temperature_gradient;
		} else {
			throw std::runtime_error("Unknown EOS type: " + eos_name);
		}

		// --- reference viscosity and conductivity ---
		// heat_capacity() needs the EOS table, so this comes after it is wired.
		const scalar T0 = 273.15;

		f.viscosity_fn = kinetic ? transport::kinetic : transport::tabulated;
		if (kinetic) f.visc0 = transport::kinetic(f, T0);
		f.cond0 = f.visc0 * f.heat_capacity() / f.Pr;

		return f;
	}
}    // namespace dacti::phy
