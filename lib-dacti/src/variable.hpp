#pragma once

#include "algebra.hpp"

namespace dacti {
	// ------------------------------------------------
	// base variables struct
	// for solution and primitive variables
	// ------------------------------------------------
	template<int N>
	struct Variable {
		static_assert(N >= 1, "Num of variables must be at least 1");

		scalar &operator[](int i) noexcept { return var[i]; }
		scalar operator[](int i) const noexcept { return var[i]; }

		void fill(scalar s) noexcept {
			for (int i = 0; i < N; ++i) var[i] = s;
		}

		Variable &operator+=(const Variable &o) noexcept {
			for (int i = 0; i < N; ++i) var[i] += o.var[i];
			return *this;
		}
		Variable &operator-=(const Variable &o) noexcept {
			for (int i = 0; i < N; ++i) var[i] -= o.var[i];
			return *this;
		}
		Variable operator+(const Variable &o) const noexcept {
			Variable r;
			for (int i = 0; i < N; ++i) r.var[i] = var[i] + o.var[i];
			return r;
		}
		Variable operator-(const Variable &o) const noexcept {
			Variable r;
			for (int i = 0; i < N; ++i) r.var[i] = var[i] - o.var[i];
			return r;
		}
		Variable operator*(scalar s) const noexcept {
			Variable r;
			for (int i = 0; i < N; ++i) r.var[i] = var[i] * s;
			return r;
		}
		Variable operator/(scalar s) const noexcept {
			Variable r;
			for (int i = 0; i < N; ++i) r.var[i] = var[i] / s;
			return r;
		}

		friend Variable operator*(scalar s, const Variable &c) noexcept { return c * s; }

		bool has_nan() const noexcept {
			bool has_nan = false;
			for (int i = 0; i < N; ++i) {
				if (std::isnan(var[i])) {
					has_nan = true;
					break;
				}
			}
			return has_nan;
		}

	private:
		scalar var[N]{};
	};

	// ------------------------------------------------
	// gradient variables
	// Layout: grad[dim * N + var]
	// ------------------------------------------------
	template<int N, int ND>
	struct Gradient {
		Variable<N> &operator[](int dim) noexcept { return grad[dim]; }
		const Variable<N> &operator[](int dim) const noexcept { return grad[dim]; }

		void clear() noexcept { grad.fill(0.0); }

	private:
		std::array<Variable<N>, ND> grad;
	};

	// ------------------------------------------------
	// type aliases for convenience
	// ------------------------------------------------
	template<typename EQ>
	using prim_t = typename EQ::prim_t;

	template<typename EQ>
	using solu_t = typename EQ::solu_t;

	template<typename EQ>
	using grad_t = typename EQ::grad_t;

	template<typename EQ>
	using matr_t = typename EQ::matr_t;

	template<typename EQ>
	using vect_t = typename EQ::vect_t;
}    // namespace dacti