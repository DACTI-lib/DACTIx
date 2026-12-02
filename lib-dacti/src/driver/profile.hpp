#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>
#include <spdlog/spdlog.h>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include "../driver.hpp"

#if __has_include("dacti_commit.hpp")
#include "dacti_commit.hpp"    // DACTI_GIT_COMMIT, written at every build (cmake/commit_stamp.cmake)
#endif

// =================================================================================
// The record of a timed run, for a parallel scaling study:
//
//		driver::profile::Timed<EQ> timed(driver, {.steps = 200, .warmup = 10});
//		timed.mesh_time = ...;                       // this rank's, if the case timed its mesh build
//		driver.run();
//		timed.write(out_dir, {{"level", "12"}, {"repeat", "1"}});
//
// Measures the steps between the warm-up and the last; no frames are written.
// Reads through Driver::on_step / on_adapt; the case's own hooks still run.
//
//   <dir>/timing.csv          one line per run, appended
//   <dir>/timing_ranks.csv    one line per rank of each run, appended (joined by `run`)
// =================================================================================
namespace dacti::driver::profile {

	struct Options {
		int steps  = 100;    // steps the run takes
		int warmup = 10;     // of which this many are left out of the measurement
	};

	using tags_t = std::vector<std::pair<std::string, std::string>>;    // the case's own columns, name and value

	namespace _intern {
		// ===== where and how the run was made ====================================
		inline std::string host_name() {
			char buf[256] = {};
			gethostname(buf, sizeof(buf) - 1);
			return buf;
		}

		inline std::string cpu_model() {
#ifdef __APPLE__
			char buf[256] = {};
			size_t n      = sizeof(buf) - 1;
			if (sysctlbyname("machdep.cpu.brand_string", buf, &n, nullptr, 0) == 0) return buf;
#else
			std::ifstream f("/proc/cpuinfo");
			for (std::string line; std::getline(f, line);)
				if (line.starts_with("model name")) {
					const size_t at = line.find(':');
					if (at != std::string::npos) return line.substr(line.find_first_not_of(" \t", at + 1));
				}
#endif
			return "unknown";
		}

		inline std::string compiler() {
#if defined(__clang__)
			return "clang " __clang_version__;
#elif defined(__GNUC__)
			return "gcc " __VERSION__;
#else
			return "unknown";
#endif
		}

		// the commit the executable was built at (cmake/commit_stamp.cmake)
		inline std::string commit() {
#ifdef DACTI_GIT_COMMIT
			return DACTI_GIT_COMMIT;
#else
			return "unknown";
#endif
		}

		// the most memory this rank has held, in MB
		inline double peak_rss_mb() {
			rusage u{};
			getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
			return static_cast<double>(u.ru_maxrss) / 1.048576e6;    // bytes
#else
			return static_cast<double>(u.ru_maxrss) / 1024.0;    // kilobytes
#endif
		}

		// a value as one csv field
		inline std::string field(std::string s) {
			std::replace(s.begin(), s.end(), ',', ' ');
			std::replace(s.begin(), s.end(), '\n', ' ');
			return s;
		}

		// ===== append a line under a header ======================================
		// A file left by an earlier layout of the record is moved aside rather
		// than mixed with this one.
		// =========================================================================
		inline void append(const std::string &path, const std::string &header, const std::string &line) {
			if (std::filesystem::exists(path)) {
				std::string first;
				std::ifstream in(path);
				std::getline(in, first);
				if (first != header) {
					std::filesystem::rename(path, path + ".old");
					spdlog::warn("{} has other columns; moved to {}.old", path, path);
				}
			}
			const bool fresh = !std::filesystem::exists(path);
			std::ofstream out(path, std::ios::app);
			if (fresh) out << header << '\n';
			out << line << '\n';
		}
	}    // namespace _intern

	// the commit the executable was built at, for a run to say which build it is of
	inline std::string build_commit() { return _intern::commit(); }

	// ===== what one rank holds and did in the measured steps =====================
	struct Rank {
		char host[64] = {};
		long leaves = 0, fluid = 0, near = 0, wall_faces = 0;    // owned leaves, the fluid ones, owned + inner ghosts, object faces of owned cells
		double busy = 0.0, exchange = 0.0, wait = 0.0, collective = 0.0, adapt = 0.0, repartition = 0.0;
		double rss_mb = 0.0;
	};

	// ===== a timed run ===========================================================
	template<typename EQ>
	struct Timed {
		Driver<EQ> &driver;
		Options opt;

		double mesh_time = 0.0;    // this rank's mesh build, if the case timed it

		// ----- set the driver up for a timed run ---------------------------------
		Timed(Driver<EQ> &_driver, Options _opt) :
		    driver(_driver), opt(_opt) {
			opt.steps  = std::max(opt.steps, 2);
			opt.warmup = std::clamp(opt.warmup, 1, opt.steps - 1);

			driver.set_writer("none");
			driver.max_time_steps = opt.steps;
			driver.dt_write       = 0.0;
			driver.write_interval = opt.steps + 1;

			driver.on_step = [this, user = driver.on_step](scalar t, int it) {
				if (user) user(t, it);
				_on_step(it);
			};
			driver.on_adapt = [this, user = driver.on_adapt] {
				if (user) user();
				_fluid = _count_fluid();
			};
		}

		// ----- the record, to the log and the two files --------------------------
		// Collective. `tags` are the case's own columns, written first.
		// -------------------------------------------------------------------------
		void write(const std::string &dir, const tags_t &tags = {}) const {
			using namespace _intern;
			const auto &s     = driver.solver;
			const auto &mpi   = s.mpi;
			const auto &now   = _last;
			const double loop = _t_last - _t_warm;
			const int steps   = _it_last - opt.warmup;
			if (steps <= 0) {
				if (mpi.is_rank0()) spdlog::warn("timed run: the run ended inside its {} warm-up steps, no record", opt.warmup);
				return;
			}

			// ----- this rank ---------------------------------------------------------
			Rank me;
			std::strncpy(me.host, host_name().c_str(), sizeof(me.host) - 1);
			me.leaves = static_cast<long>(s.cell_view_own().size());
			me.fluid  = _count_fluid();
			me.near   = static_cast<long>(s.cell_view_near().size());
			for (const auto &bf: s.mesh.faces.object) me.wall_faces += s.mesh.is_owned(bf.inner);
			me.exchange    = now.exchange - _warm.exchange;
			me.wait        = now.wait - _warm.wait;
			me.collective  = now.collective - _warm.collective;
			me.adapt       = _adapt_last - _adapt_warm;
			me.repartition = _repart_last - _repart_warm;
			me.busy        = loop - me.wait - me.collective;
			me.rss_mb      = peak_rss_mb();

			const std::vector<Rank> ranks = parallel::allgather_v(mpi, std::vector<Rank>{me});

			// ----- the work: cell updates in the measured steps ----------------------
			const bool acti      = _is_acti();
			const double updates = static_cast<double>(mpi.sum(static_cast<scalar>(acti ? _acti_last - _acti_warm : _updates)));
			const long msgs      = mpi.sum(now.messages - _warm.messages);
			const long bytes     = mpi.sum(now.bytes - _warm.bytes);
			const long moves     = mpi.sum(now.cells_moved - _warm.cells_moved);
			const long recuts    = now.recuts - _warm.recuts;
			const scalar drift   = mpi.max(static_cast<scalar>(now.drift));
			const scalar mesh_s  = mpi.max(static_cast<scalar>(mesh_time));

			// ACTI's time levels at the last step: fluid cells on each
			std::vector<long> levels;
			if (acti) {
				std::array<long, 32> mine{};
				for (const idtype i: s.cell_view_own())
					if (s.mesh.is_active(i) && s.acti_level_arr[i] >= 0) mine[static_cast<size_t>(s.acti_level_arr[i])]++;
				for (const long n: mine) levels.push_back(mpi.sum(n));
				while (!levels.empty() && levels.back() == 0) levels.pop_back();
			}
			// what the layouts of an adapting run cost since the start, growing the
			// mesh included, by part: the mean over the ranks and the slowest one
			std::string layout_parts, layout_counts;
			if (driver.adapts() && s.mesh.slice) {
				const auto &lc  = s.mesh.slice->layout_cost;
				const auto &rc  = s.mesh.rebuild_cost;
				const auto part = [&](const char *name, double x) {
					const double mean = mpi.sum(x) / static_cast<double>(mpi.size);
					return fmt::format("{} {:.2f} / {:.2f}", name, mean, mpi.max(x));
				};
				layout_parts = part("move", lc.move) + " | " + part("halo", lc.halo) + " | " + part("distance", rc.distance) + " | " +
				               part("faces", rc.faces) + " | " + part("normals", rc.normal) + " | " + part("rest", rc.rest);
				layout_counts = fmt::format("{} layouts a rank, {:.1f} of them without a rebuild | the surface asked for {} cells and {} faces, "
				                            "{} cells far by their kin",
				                            lc.layouts,
				                            static_cast<double>(mpi.sum(lc.kept)) / static_cast<double>(mpi.size),
				                            mpi.sum(rc.cells_asked),
				                            mpi.sum(rc.faces_asked),
				                            mpi.sum(rc.cells_inferred));
			}
			if (!mpi.is_rank0()) return;

			// ----- over the ranks ----------------------------------------------------
			const double P = static_cast<double>(ranks.size());
			Rank sum, lo = ranks[0], hi = ranks[0];
			std::set<std::string> nodes;
			for (const Rank &r: ranks) {
				nodes.insert(r.host);
				sum.leaves += r.leaves, sum.fluid += r.fluid, sum.near += r.near, sum.wall_faces += r.wall_faces;
				sum.busy += r.busy, sum.exchange += r.exchange, sum.wait += r.wait, sum.collective += r.collective;
				sum.adapt += r.adapt, sum.repartition += r.repartition, sum.rss_mb += r.rss_mb;
				lo.busy = std::min(lo.busy, r.busy), hi.busy = std::max(hi.busy, r.busy);
				hi.fluid  = std::max(hi.fluid, r.fluid);
				hi.rss_mb = std::max(hi.rss_mb, r.rss_mb);
			}
			const double rate = updates / loop;    // fluid cell updates per second, all ranks

			char stamp[32];
			const std::time_t t = std::time(nullptr);
			std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
			const char *job = std::getenv("SLURM_JOB_ID");

			std::string level_list;
			for (size_t l = 0; l < levels.size(); l++) level_list += (l ? ";" : "") + std::to_string(levels[l]);

			// ----- the log -----------------------------------------------------------
			spdlog::info("timing: {} ranks on {} node(s) | {} fluid cells of {} leaves | {} steps in {:.3f} s | "
			             "{:.3e} cell updates/s, {:.3e} per rank",
			             ranks.size(),
			             nodes.size(),
			             sum.fluid,
			             sum.leaves,
			             steps,
			             loop,
			             rate,
			             rate / P);
			spdlog::info("        busy {:.3f} s a rank ({:.3f} to {:.3f}) | exchange {:.1f}%, wait {:.1f}%, collectives {:.1f}% | "
			             "ghost work {:.1f}% | fullest rank {:.2f} x the mean",
			             sum.busy / P,
			             lo.busy,
			             hi.busy,
			             100.0 * sum.exchange / P / loop,
			             100.0 * sum.wait / P / loop,
			             100.0 * sum.collective / P / loop,
			             100.0 * static_cast<double>(sum.near - sum.leaves) / static_cast<double>(sum.leaves),
			             static_cast<double>(hi.fluid) * P / static_cast<double>(sum.fluid));
			spdlog::info("        mesh build {:.2f} s | peak memory {:.0f} MB in all, {:.0f} MB the largest rank", mesh_s, sum.rss_mb, hi.rss_mb);
			if (driver.adapts())
				spdlog::info("        adapt {:.1f}%, repartition {:.1f}% | the curve cut afresh {} times, {} cells changed rank",
				             100.0 * sum.adapt / P / loop,
				             100.0 * sum.repartition / P / loop,
				             recuts,
				             moves);
			if (!layout_parts.empty()) {
				spdlog::info("        layouts, s since the start, mean / slowest rank: {}", layout_parts);
				spdlog::info("        {}", layout_counts);
			}
			if (acti) spdlog::info("        fluid cells on ACTI's time levels, coarsest step first: {}", level_list);

			// ----- timing.csv --------------------------------------------------------
			std::string head, line;
			for (const auto &[name, value]: tags) head += name + ",", line += field(value) + ",";
			head += "run,job,host,nodes,cpu,compiler,commit,evolve,ranks,cells,leaves,steps,loop_s,cell_updates,updates_per_s,"
			        "busy_mean_s,busy_min_s,busy_max_s,exchange_s,wait_s,collective_s,adapt_s,repartition_s,migrations,drift,"
			        "ghost_cells,fluid_skew,messages,mbytes,mesh_build_s,rss_sum_mb,rss_max_mb,acti_levels";
			char buf[2048];
			std::snprintf(buf, sizeof(buf), "%s,%s,%s,%zu,%s,%s,%s,%s,%zu,%ld,%ld,%d,%.6f,%.6e,%.6e,"
			                                "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%ld,%.4f,"
			                                "%ld,%.4f,%ld,%.3f,%.4f,%.1f,%.1f,%s",
			              stamp,
			              job ? job : "",
			              field(ranks[0].host).c_str(),
			              nodes.size(),
			              field(cpu_model()).c_str(),
			              field(compiler()).c_str(),
			              field(commit()).c_str(),
			              acti ? "acti" : "global",
			              ranks.size(),
			              sum.fluid,
			              sum.leaves,
			              steps,
			              loop,
			              updates,
			              rate,
			              sum.busy / P,
			              lo.busy,
			              hi.busy,
			              sum.exchange / P,
			              sum.wait / P,
			              sum.collective / P,
			              sum.adapt / P,
			              sum.repartition / P,
			              moves,
			              static_cast<double>(drift),
			              sum.near - sum.leaves,
			              static_cast<double>(hi.fluid) * P / static_cast<double>(sum.fluid),
			              msgs,
			              static_cast<double>(bytes) / 1.048576e6,
			              static_cast<double>(mesh_s),
			              sum.rss_mb,
			              hi.rss_mb,
			              level_list.c_str());
			append(dir + "/timing.csv", head, line + buf);

			// ----- timing_ranks.csv --------------------------------------------------
			const std::string rank_head = "run,ranks,rank,host,leaves,cells,near,wall_faces,busy_s,exchange_s,wait_s,collective_s,"
			                              "adapt_s,repartition_s,rss_mb";
			for (size_t r = 0; r < ranks.size(); r++) {
				const Rank &k = ranks[r];
				std::snprintf(buf, sizeof(buf), "%s,%zu,%zu,%s,%ld,%ld,%ld,%ld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.1f", stamp, ranks.size(), r, field(k.host).c_str(), k.leaves, k.fluid, k.near, k.wall_faces, k.busy, k.exchange, k.wait, k.collective, k.adapt, k.repartition, k.rss_mb);
				append(dir + "/timing_ranks.csv", rank_head, buf);
			}
			spdlog::info("Appended the record to {}/timing.csv and timing_ranks.csv", dir);
		}

	private:
		double _t_warm = 0.0, _t_last = 0.0;
		int _it_last = 0;
		parallel::MpiStats _warm, _last;    // the counters on leaving the warm-up step and the last one
		double _adapt_warm = 0.0, _repart_warm = 0.0, _adapt_last = 0.0, _repart_last = 0.0;
		scalar _acti_warm = 0.0, _acti_last = 0.0;
		long _fluid     = -1;     // this rank's fluid cells, counted again after each adapt
		scalar _updates = 0.0;    // under a global step: fluid cells, summed over the measured steps

		bool _is_acti() const {
			const auto &s = driver.solver;
			return !s.acti_level_arr.empty() && s.acti_level_arr.size() == static_cast<size_t>(s.mesh.tree.size());
		}

		long _count_fluid() const {
			long n = 0;
			for (const idtype i: driver.solver.cell_view_own()) n += driver.solver.mesh.is_active(i);
			return n;
		}

		// ----- after every step: a reading, kept as the warm-up's or the last ----
		// Driver::on_step runs before the step's adapt, so two readings bracket as
		// many adapts as steps.
		// -------------------------------------------------------------------------
		void _on_step(int it) {
			if (_fluid < 0) _fluid = _count_fluid();
			if (it > opt.warmup) _updates += static_cast<scalar>(_fluid);

			_last        = parallel::mpi_stats;
			_adapt_last  = driver.adapt_time;
			_repart_last = driver.repartition_time;
			_acti_last   = driver.solver.acti_updates;
			_it_last     = it;
			_t_last      = parallel::mpi_clock();
			if (it != opt.warmup) return;

			_warm        = _last;
			_adapt_warm  = _adapt_last;
			_repart_warm = _repart_last;
			_acti_warm   = _acti_last;
			_t_warm      = _t_last;
		}
	};
}    // namespace dacti::driver::profile
