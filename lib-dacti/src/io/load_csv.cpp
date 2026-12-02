#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include <spdlog/spdlog.h>

#include "load_csv.hpp"

namespace dacti::io::_intern {

	// linear interpolation at coordinate q; throws if outside the range
	CsvData::InteriorRow CsvData::at(scalar q) const {
		// the end cell centers may fall just outside the range by the print
		// precision of the CSV coordinates: snap them onto the end rows
		if (!interior.empty()) {
			const scalar tol = 1e-3 * (interior.back().x - interior.front().x) / (scalar) interior.size();
			if (q < interior.front().x && q >= interior.front().x - tol) q = interior.front().x;
			if (q > interior.back().x && q <= interior.back().x + tol) q = interior.back().x;
		}

		if (interior.empty() || q < interior.front().x || q > interior.back().x) {
			spdlog::error("CsvData::at: q={} outside profile range [{}, {}]",
			              q,
			              interior.empty() ? 0.0 : interior.front().x,
			              interior.empty() ? 0.0 : interior.back().x);
			throw std::out_of_range("CsvData::at: coordinate outside profile range");
		}

		auto it = std::lower_bound(interior.begin(), interior.end(), q, [](const InteriorRow &r, scalar val) { return r.x < val; });
		if (it == interior.begin()) return interior.front();

		const InteriorRow &hi = *it;
		const InteriorRow &lo = *(it - 1);
		const scalar w        = (hi.x == lo.x) ? 0.0 : (q - lo.x) / (hi.x - lo.x);

		auto lerp = [&](scalar a, scalar b) { return a + w * (b - a); };
		return InteriorRow{q, lerp(lo.rho, hi.rho), lerp(lo.u, hi.u), lerp(lo.T, hi.T), lerp(lo.p, hi.p)};
	}

	// nearest wall row to coordinate q; nullptr if no wall rows present
	const CsvData::BoundaryRow *CsvData::nearest_wall(scalar q) const {
		const BoundaryRow *best = nullptr;
		scalar best_d           = MAX_VAL;
		for (const auto &wr: boundary) {
			const scalar d = std::abs(wr.x - q);
			if (d < best_d) {
				best_d = d;
				best   = &wr;
			}
		}
		return best;
	}


	CsvData read_csv(const std::string &path) {
		std::ifstream file(path);
		if (!file.is_open()) {
			spdlog::error("read_csv: cannot open '{}'", path);
			throw std::runtime_error("cannot open reference CSV");
		}

		std::string line;
		if (!std::getline(file, line)) {
			spdlog::error("read_csv: '{}' is empty", path);
			throw std::runtime_error("empty reference CSV");
		}

		// ----- parse header: column name -> index --------------------------------
		std::unordered_map<std::string, int> col;
		{
			std::stringstream ss(line);
			std::string name;
			int idx = 0;
			while (std::getline(ss, name, ',')) {
				name.erase(0, name.find_first_not_of(" \t\r\n"));
				name.erase(name.find_last_not_of(" \t\r\n") + 1);
				col[name] = idx++;
			}
		}
		for (const char *req: {"x", "rho", "u", "T", "p"}) {
			if (!col.count(req)) {
				spdlog::error("read_csv: '{}' missing required column '{}'", path, req);
				throw std::runtime_error("missing required column in reference CSV");
			}
		}
		const bool has_wall = col.count("wall_stress_x") && col.count("wall_stress_y") &&
		                      col.count("wall_stress_z") && col.count("wall_heat");

		// ----- parse rows --------------------------------------------------------
		CsvData csv_data;
		while (std::getline(file, line)) {
			if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;

			std::vector<scalar> vals;
			std::stringstream ss(line);
			std::string field;
			// a blank field (interior rows have no wall data) reads as nan
			while (std::getline(ss, field, ',')) {
				const bool blank = field.find_first_not_of(" \t\r\n") == std::string::npos;
				vals.push_back(blank ? std::nan("") : std::stod(field));
			}
			vals.resize(std::max(vals.size(), col.size()), std::nan(""));    // trailing blanks

			auto get       = [&](const char *name) { return vals[col.at(name)]; };
			const scalar x = get("x");
			csv_data.interior.push_back({x, get("rho"), get("u"), get("T"), get("p")});

			if (has_wall) {
				const scalar sx = get("wall_stress_x");
				const scalar sy = get("wall_stress_y");
				const scalar sz = get("wall_stress_z");
				const scalar q  = get("wall_heat");
				if (!(std::isnan(sx) || std::isnan(sy) || std::isnan(sz) || std::isnan(q)))
					csv_data.boundary.push_back({x, {sx, sy, sz}, q});
			}
		}

		std::sort(csv_data.interior.begin(),
		          csv_data.interior.end(),
		          [](const CsvData::InteriorRow &a, const CsvData::InteriorRow &b) { return a.x < b.x; });
		return csv_data;
	}

}    // namespace dacti::io::_intern
