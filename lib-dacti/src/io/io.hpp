#pragma once

#include <functional>

#include "io/gather.hpp"
#include "io/save_csv.hpp"
#include "io/save_htg.hpp"
#include "io/save_vtu.hpp"

namespace dacti::io {
	// ----- Unified writer signatures for various output formats (HTG, etc.) ------
	template<typename EQ>
	using writer_t = std::function<void(const std::string &path,
	                                    const Solver<EQ> &solver,
	                                    const std::vector<driver::field_observer_t<EQ>> &extra_fields)>;

	// ----- writer factory --------------------------------------------------------
	// broadcast_axis is only for csv (center-line axis). Distributed, htg and csv
	// gather onto rank 0 (io::gathered); vtu writes pieces and a .pvtu index;
	// "none" writes nothing.
	template<typename EQ>
	writer_t<EQ> make_writer(const std::string &format, int broadcast_axis = 1) {
		using fields_t = std::vector<driver::field_observer_t<EQ>>;
		if (format == "htg")
			return gathered<EQ>([](const std::string &path, const auto &state, const fields_t &fields) {
				save_htg(path, state, fields);
			});
		if (format == "vtu")
			return [](const std::string &path, const Solver<EQ> &solver, const fields_t &fields) {
				save_vtu(path, solver, fields);
			};
		if (format == "csv")
			return gathered<EQ>([broadcast_axis](const std::string &path, const auto &state, const fields_t &fields) {
				save_csv(path, state, broadcast_axis, fields);
			});
		if (format == "none")
			return [](const std::string &, const Solver<EQ> &, const fields_t &) {};
		throw std::invalid_argument("unknown writer: " + format);
	}
}    // namespace dacti::io
