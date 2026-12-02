#pragma once
// ----------------------------------------------------------------------------
// Checkpoint / restart -- SERIAL ONLY.
// TODO parallel: every rank writes the same file, ghosts are included and there is
// no global order. Fix: a collective MPI-IO write of owned cells at their slice
// offset (parallel::Partition), rank-count independent. Until then a distributed
// checkpoint.bin is garbage; parallel output goes through io/save_vtu.hpp.
// ----------------------------------------------------------------------------

#include "../mesh.hpp"
#include "../solver.hpp"
#include <filesystem>
#include <fstream>
#include <spdlog/spdlog.h>
#include <stdexcept>

namespace dacti::io {

	namespace _intern {
		template<typename T>
		void write_vec(std::ofstream &f, const std::vector<T> &v) {
			size_t n = v.size();
			f.write(reinterpret_cast<const char *>(&n), sizeof(n));
			f.write(reinterpret_cast<const char *>(v.data()), n * sizeof(T));
		}

		template<typename T>
		void read_vec(std::ifstream &f, std::vector<T> &v) {
			size_t n;
			f.read(reinterpret_cast<char *>(&n), sizeof(n));
			v.resize(n);
			f.read(reinterpret_cast<char *>(v.data()), n * sizeof(T));
		}

		inline void mkdir(const std::string &path) {
			if (auto sep = path.rfind('/'); sep != std::string::npos)
				std::filesystem::create_directories(path.substr(0, sep));
		}

		template<int ND>
		void write_mesh(std::ofstream &f, const Mesh<ND> &mesh) {
			f.write(reinterpret_cast<const char *>(&mesh.tree.max_level), sizeof(mesh.tree.max_level));
			// domain size as one scalar, matching the existing format. Mesh::length
			// is now per-dimension, but the constructor still builds a cube (see its
			// TODO), so [0] is the whole story; revisit when boxes go non-cubic.
			const scalar domain_L = mesh.length[0];
			f.write(reinterpret_cast<const char *>(&domain_L), sizeof(domain_L));
			f.write(reinterpret_cast<const char *>(mesh.periodic.data()), ND * sizeof(bool));
			write_vec(f, mesh.tree.get_leaves());
			// active is per-cell state that lives outside tree::Node, so it has to
			// be serialized alongside the leaf array rather than riding inside it
			write_vec(f, mesh.active);
			write_vec(f, mesh.faces.domain);
			write_vec(f, mesh.faces.object);
			write_vec(f, mesh.faces.inside);
		}

		template<int ND>
		void read_mesh(std::ifstream &f, Mesh<ND> &mesh) {
			int saved_max_level;
			scalar saved_L;
			f.read(reinterpret_cast<char *>(&saved_max_level), sizeof(saved_max_level));
			f.read(reinterpret_cast<char *>(&saved_L), sizeof(saved_L));

			if (saved_max_level != mesh.tree.max_level || saved_L != mesh.length[0])
				throw std::runtime_error("checkpoint: max_level or L mismatch");

			f.read(reinterpret_cast<char *>(mesh.periodic.data()), ND * sizeof(bool));

			std::vector<typename Mesh<ND>::node_t> leaves;
			read_vec(f, leaves);
			mesh.tree.set_leaves(std::move(leaves));
			read_vec(f, mesh.active);

			read_vec(f, mesh.faces.domain);
			read_vec(f, mesh.faces.object);
			read_vec(f, mesh.faces.inside);
		}
	}    // namespace _intern

	// ----- mesh ---------------------------------------------------------------

	template<int ND>
	void dump(const std::string &path, const Mesh<ND> &mesh) {
		_intern::mkdir(path);
		std::ofstream f(path, std::ios::binary);
		if (!f) throw std::runtime_error("checkpoint::dump_mesh: cannot open " + path);
		_intern::write_mesh(f, mesh);
		spdlog::info("checkpoint: dumped mesh ({} leaves) to '{}'", mesh.tree.size(), path);
	}

	template<int ND>
	void load(const std::string &path, Mesh<ND> &mesh) {
		std::ifstream f(path, std::ios::binary);
		if (!f) throw std::runtime_error("checkpoint::load_mesh: cannot open " + path);
		_intern::read_mesh(f, mesh);
		spdlog::info("checkpoint: loaded mesh ({} leaves) from '{}'", mesh.tree.size(), path);
	}

	// ----- solver -------------------------------------------------------------
	template<typename EQ>
	void dump(const std::string &path, const Solver<EQ> &solver, scalar t, int frame) {
		_intern::mkdir(path);
		std::ofstream f(path, std::ios::binary);
		if (!f) throw std::runtime_error("checkpoint::dump: cannot open " + path);

		f.write(reinterpret_cast<const char *>(&t), sizeof(t));
		f.write(reinterpret_cast<const char *>(&frame), sizeof(frame));

		_intern::write_mesh(f, solver.mesh);
		_intern::write_vec(f, solver.U_arr);

		spdlog::info("checkpoint: dumped frame {} (t={:.4e}) to '{}'", frame, t, path);
	}

	template<typename EQ>
	std::pair<scalar, int> load(const std::string &path, Solver<EQ> &solver) {
		std::ifstream f(path, std::ios::binary);
		if (!f) throw std::runtime_error("checkpoint::load: cannot open " + path);

		scalar t;
		int frame;
		f.read(reinterpret_cast<char *>(&t), sizeof(t));
		f.read(reinterpret_cast<char *>(&frame), sizeof(frame));

		_intern::read_mesh(f, solver.mesh);

		const size_t n = solver.mesh.tree.size();
		solver.alloc_fields();

		_intern::read_vec(f, solver.U_arr);
		for (size_t i = 0; i < n; ++i)
			solver.W_arr[i] = solver.eqn.to_primitive(solver.U_arr[i]);

		spdlog::info("checkpoint: loaded frame {} (t={:.4e}) from '{}'", frame, t, path);
		return {t, frame};
	}

}    // namespace dacti::io
