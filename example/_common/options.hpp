#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <source_location>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

// =================================================================================
// The command line of an example: --name=value options and bare --flag switches,
// each read into a field of the example's own Args, the field's type saying how
// the value reads.
//
//   Args a;
//   example::Options opt(argc, argv);
//   opt.get("level", a.level);       // int:    --level=10
//   opt.get("travel", a.travel);     // double: --travel=1.5
//   opt.get("evolve", a.evolve);     // string: --evolve=muscl_hancock
//   opt.get("no-sync", a.no_sync);   // bool:   --no-sync, --no-sync=off
//   opt.get("levels", a.levels);     // vector: --levels=9,10,11
//   opt.get("levels", a.lo, a.hi);   // pair:   --levels=9,11
//   opt.get("mesh", a.mesh, {"amr", "static"});   // one of these
//   if (opt.has("tensor")) a.force = false;      // a switch setting something
//   opt.done();
//
// An option not given leaves its field at its default; given twice, the last
// one counts. done() rejects whatever no get() asked for, so a misspelt option
// stops the run instead of being ignored. A value that does not read as the
// field's type stops it too. Arguments not starting with -- are positional:
// opt.positional(0, a.level) reads the first, opt.positional() hands all of
// them over, and done() rejects any beyond those read.
//
// The options also know the example they belong to, from the source file that
// makes them:
//
//   opt.name    // "double_mach", in example/double_mach/double_mach.cpp
//   opt.out     // "example/double_mach/out"
//
// The default argument is evaluated where Options is made, so these are the
// calling .cpp file's, never this header's. `out` is relative to the repository
// root, where every example is started from; the writers create it.
// =================================================================================
namespace example {

	class Options {
	public:
		std::string name;    // the example's source file without its extension
		std::string out;     // example/<its directory>/out

		Options(int argc, char **argv, std::source_location here = std::source_location::current()) {
			const std::filesystem::path src(here.file_name());
			name = src.stem().string();
			out  = "example/" + src.parent_path().filename().string() + "/out";

			for (int i = 1; i < argc; i++) {
				const std::string s = argv[i];
				if (!s.starts_with("--")) {
					positional_.push_back(s);
					continue;
				}
				const auto eq = s.find('=');
				args_.push_back({s.substr(2, eq == std::string::npos ? std::string::npos : eq - 2),
				                 eq == std::string::npos ? std::string() : s.substr(eq + 1),
				                 eq != std::string::npos,
				                 false});
			}
		}

		// ----- one option into `out`, if given ---------------------------------
		template<typename T>
		void get(std::string_view name, T &out) {
			for (auto &a : args_) {
				if (a.name != name) continue;
				a.used = true;
				read(a, out);
			}
		}

		// ----- one option that must be one of `allowed` --------------------------
		template<typename T>
		void get(std::string_view name, T &out, std::initializer_list<std::type_identity_t<T>> allowed) {
			for (auto &a : args_) {
				if (a.name != name) continue;
				a.used = true;
				read(a, out);
				bool ok = false;
				for (const auto &v : allowed) ok = ok || v == out;
				if (!ok) fail(a, "not one of the choices in the header of this example");
			}
		}

		// ----- two values, <first>,<second> ------------------------------------
		template<typename T>
		void get(std::string_view name, T &first, T &second) {
			for (auto &a : args_) {
				if (a.name != name) continue;
				a.used = true;
				std::vector<T> v;
				read(a, v);
				if (v.size() != 2) fail(a, "takes two values, <first>,<second>");
				first  = v[0];
				second = v[1];
			}
		}

		// ----- whether a bare switch or an option of that name was given -------
		bool has(std::string_view name) {
			bool given = false;
			for (auto &a : args_)
				if (a.name == name) a.used = given = true;
			return given;
		}

		// ----- the i-th argument without a leading --, if given ------------------
		template<typename T>
		void positional(size_t i, T &out) {
			if (i >= positional_.size()) return;
			n_positional_read_ = std::max(n_positional_read_, i + 1);
			out = parse<T>(Arg{"", positional_[i], true, true}, positional_[i]);
		}

		// ----- all the arguments without a leading -- ---------------------------
		const std::vector<std::string> &positional() {
			n_positional_read_ = positional_.size();
			return positional_;
		}

		// ----- stop on any option no get() or has() asked for ------------------
		void done() const {
			bool bad = false;
			for (const auto &a : args_)
				if (!a.used) {
					std::printf("unknown option --%s -- see the header of this example\n", a.name.c_str());
					bad = true;
				}
			for (size_t i = n_positional_read_; i < positional_.size(); i++) {
				std::printf("unexpected argument %s -- see the header of this example\n", positional_[i].c_str());
				bad = true;
			}
			if (bad) std::exit(1);
		}

	private:
		struct Arg {
			std::string name;
			std::string value;
			bool has_value;
			bool used;
		};

		[[noreturn]] static void fail(const Arg &a, const char *what) {
			if (a.name.empty())
				std::printf("argument %s: %s\n", a.value.c_str(), what);
			else if (a.has_value)
				std::printf("option --%s=%s: %s\n", a.name.c_str(), a.value.c_str(), what);
			else
				std::printf("option --%s: %s\n", a.name.c_str(), what);
			std::exit(1);
		}

		// ----- one value of an arithmetic or string type -----------------------
		template<typename T>
		static T parse(const Arg &a, const std::string &v) {
			if constexpr (std::is_same_v<T, std::string>) {
				return v;
			} else if constexpr (std::is_same_v<T, bool>) {
				if (v == "true" || v == "on" || v == "1") return true;
				if (v == "false" || v == "off" || v == "0") return false;
				fail(a, "not on or off");
			} else {
				static_assert(std::is_arithmetic_v<T>, "an option reads into a number, a string, a bool or a vector of them");
				size_t end = 0;
				T x{};
				try {
					if constexpr (std::is_floating_point_v<T>)
						x = static_cast<T>(std::stod(v, &end));
					else
						x = static_cast<T>(std::stoll(v, &end));
				} catch (...) {
					end = 0;
				}
				if (v.empty() || end != v.size()) fail(a, std::is_floating_point_v<T> ? "not a number" : "not an integer");
				return x;
			}
		}

		template<typename T>
		static void read(const Arg &a, T &out) {
			if constexpr (std::is_same_v<T, bool>) {
				out = a.has_value ? parse<bool>(a, a.value) : true;    // a bare switch is true
			} else {
				if (!a.has_value) fail(a, "needs a value");
				out = parse<T>(a, a.value);
			}
		}

		template<typename T>
		static void read(const Arg &a, std::vector<T> &out) {
			if (!a.has_value) fail(a, "needs a value");
			out.clear();
			size_t start = 0;
			while (true) {
				const auto comma = a.value.find(',', start);
				out.push_back(parse<T>(a, a.value.substr(start, comma - start)));
				if (comma == std::string::npos) break;
				start = comma + 1;
			}
		}

		std::vector<Arg> args_;
		std::vector<std::string> positional_;
		size_t n_positional_read_ = 0;
	};

	// ===== a run-name tag: _<prefix><value>, or nothing at the default ===========
	//   opt.name + tag("L", a.level, LEVEL) + tag("travel", a.travel, TRAVEL)
	//   -> double_mach, double_mach_L9, double_mach_L9_travel1.5
	// Numbers print as %g would: 2.0 as 2, 1.5 as 1.5.
	// =============================================================================
	template<typename T>
	std::string tag(std::string_view prefix, const T &value, const T &fallback) {
		if (value == fallback) return "";
		std::ostringstream s;
		s << '_' << prefix << value;
		return s.str();
	}

}    // namespace example
