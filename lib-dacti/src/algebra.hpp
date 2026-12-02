#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

namespace dacti {
	/// frequently used types
	using scalar = double;
	using idtype = int32_t;

	using vector = std::vector<scalar>;

	// spatial vector (position, normal, offset); vect_t<EQ> is the per-equation form
	template<int ND>
	using vect = std::array<scalar, ND>;

	// ----- axis vocabulary ---------------------------------------------------
	// Dim names an axis, Dir names one of the two faces normal to an axis.
	// They are related by dir = 2 * dim + (negative ? 1 : 0), so Dir also
	// indexes the per-face boundary-condition arrays.
	enum Dim : uint8_t {
		X,
		Y,
		Z
	};

	enum Dir : uint8_t {
		X_POS,    // +x
		X_NEG,    // -x
		Y_POS,    // +y
		Y_NEG,    // -y
		Z_POS,    // +z
		Z_NEG     // -z
	};

	constexpr Dim dim_of(Dir d) noexcept { return static_cast<Dim>(d / 2); }
	// +1 for a face on the positive side, -1 on the negative side
	constexpr int sgn_of(Dir d) noexcept { return (d % 2 == 0) ? +1 : -1; }
	constexpr Dir dir_of(int dim, int sgn) noexcept {
		return static_cast<Dir>(2 * dim + (sgn > 0 ? 0 : 1));
	}

	static constexpr auto MAX_VAL = std::numeric_limits<scalar>::max();
	static constexpr auto MIN_VAL = std::numeric_limits<scalar>::min();
	static constexpr auto EPSILON = std::numeric_limits<double>::epsilon();
	static constexpr auto PI      = std::numbers::pi_v<scalar>;
	static constexpr auto SQRT2   = std::numbers::sqrt2_v<scalar>;

	template<typename T, size_t N>
	constexpr std::array<T, N> array_fill(const T val) {
		std::array<T, N> arr;
		arr.fill(val);
		return arr;
	}

	template<typename T, size_t N>
	std::array<T, N> operator*(const T s, const std::array<T, N> &arr) {
		std::array<T, N> res;
		for (size_t i = 0; i < N; i++) {
			res[i] = s * arr[i];
		}
		return res;
	}

	template<typename T, size_t N>
	std::array<T, N> operator*(const std::array<T, N> &arr, const T s) {
		std::array<T, N> res;
		for (size_t i = 0; i < N; i++) {
			res[i] = arr[i] * s;
		}
		return res;
	}

	template<typename T, size_t N>
	std::array<T, N> operator/(const std::array<T, N> &arr, const T s) {
		std::array<T, N> res;
		for (size_t i = 0; i < N; i++) {
			res[i] = arr[i] / s;
		}
		return res;
	}

	template<typename T, size_t N>
	std::array<T, N> operator+(const std::array<T, N> &arr1, const std::array<T, N> &arr2) {
		std::array<T, N> res;
		for (size_t i = 0; i < N; i++) {
			res[i] = arr1[i] + arr2[i];
		}
		return res;
	}

	template<typename T, size_t N>
	std::array<T, N> &operator+=(std::array<T, N> &arr1, const std::array<T, N> &arr2) {
		for (size_t i = 0; i < N; i++)
			arr1[i] += arr2[i];
		return arr1;
	}

	template<typename T, size_t N>
	std::array<T, N> &operator-=(std::array<T, N> &arr1, const std::array<T, N> &arr2) {
		for (size_t i = 0; i < N; i++)
			arr1[i] -= arr2[i];
		return arr1;
	}

	template<typename T, size_t N>
	std::array<T, N> operator-(const std::array<T, N> &arr1, const std::array<T, N> &arr2) {
		std::array<T, N> res;
		for (size_t i = 0; i < N; i++) {
			res[i] = arr1[i] - arr2[i];
		}
		return res;
	}

	template<size_t NewSize, typename T, size_t OldSize>
	std::array<T, NewSize> array_inflate(const std::array<T, OldSize> &src) {
		std::array<T, NewSize> res;
		std::ranges::copy(src, res.begin());

		return res;
	}

	template<size_t N, typename T>
	constexpr std::array<T, N> array_fill(T value) {
		std::array<T, N> a{};
		a.fill(value);
		return a;
	}

	template<typename T2, size_t N, typename T1>
	std::array<T2, N> array_cast(const std::array<T1, N> &src) {
		std::array<T2, N> res;
		for (size_t i = 0; i < N; i++)
			res[i] = static_cast<T2>(src[i]);
		return res;
	}

	template<size_t N, typename T>
	std::array<T, N> add_scalar(const std::array<T, N> &arr, T value) {
		std::array<T, N> res;
		for (size_t i = 0; i < N; i++) {
			res[i] = arr[i] + value;
		}
		return res;
	}

	template<int ND, typename Fn>
	void for_each_codim(int d, Fn &&func) {
		for (int i = 0; i < ND; i++) {
			if (i == d) continue;
			func(i);
		}
	}

	template<typename T, size_t N>
	scalar norm2(const std::array<T, N> &arr) {
		scalar res = 0.0;
		for (size_t i = 0; i < N; i++) {
			res += arr[i] * arr[i];
		}
		return res;
	}

	template<typename T, size_t N>
	scalar norm(const std::array<T, N> &arr) {
		return std::sqrt(norm2(arr));
	}

	template<typename T, size_t N>
	scalar inner(const std::array<T, N> &arr1, const std::array<T, N> &arr2) {
		scalar res = 0.0;
		for (size_t i = 0; i < N; i++) {
			res += arr1[i] * arr2[i];
		}
		return res;
	}

	template<typename T>
	std::array<T, 3> cross(const std::array<T, 3> &a, const std::array<T, 3> &b) {
		return {a[1] * b[2] - a[2] * b[1],
		        a[2] * b[0] - a[0] * b[2],
		        a[0] * b[1] - a[1] * b[0]};
	}
}    // namespace dacti
