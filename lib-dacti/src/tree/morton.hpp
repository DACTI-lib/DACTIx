#pragma once
#include <array>
#include <cstdint>

namespace dacti::tree {
	using coor_t = uint32_t;
	using code_t = uint64_t;

	template<int D>
	struct Morton {
		static_assert(D >= 1 && D <= 3, "Num of dims must be 1, 2, or 3");

		// static constexpr int MAX_BITS = 64 / D;    // max usable bits per dim

		/**
		 * @brief expand an integer such that each bit is D positions apart
		 *  D = 1: no-op          bits stay packed
		 *  D = 2: stride 2       b b b b  →  0b 0b 0b 0b
		 *  D = 3: stride 3       b b b b  →  00b 00b 00b 00b
		 */
		static constexpr code_t spread(coor_t v) noexcept {
			if constexpr (D == 1) {
				return v;

			} else if constexpr (D == 2) {
				// expand 32 -> 64 bits
				code_t x = v;

				x = (x | (x << 16)) & 0x0000ffff0000ffffULL;
				x = (x | (x << 8)) & 0x00ff00ff00ff00ffULL;
				x = (x | (x << 4)) & 0x0f0f0f0f0f0f0f0fULL;
				x = (x | (x << 2)) & 0x3333333333333333ULL;
				x = (x | (x << 1)) & 0x5555555555555555ULL;
				return x;

			} else {
				// clamp to 21 bits
				code_t x = v & 0x1fffffULL;

				x = (x | (x << 32)) & 0x1f00000000ffffULL;
				x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
				x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
				x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
				x = (x | (x << 2)) & 0x1249249249249249ULL;
				return x;
			}
		}

		/**
		 * @brief inverse op of spread: squeeze every D bit
		 */
		static constexpr coor_t squeeze(code_t v) noexcept {
			if constexpr (D == 1) {
				return static_cast<coor_t>(v);

			} else if constexpr (D == 2) {
				v &= 0x5555555555555555ULL;
				v  = (v | (v >> 1)) & 0x3333333333333333ULL;
				v  = (v | (v >> 2)) & 0x0f0f0f0f0f0f0f0fULL;
				v  = (v | (v >> 4)) & 0x00ff00ff00ff00ffULL;
				v  = (v | (v >> 8)) & 0x0000ffff0000ffffULL;
				v  = (v | (v >> 16)) & 0x00000000ffffffffULL;
				return static_cast<coor_t>(v);

			} else {
				v &= 0x1249249249249249ULL;
				v  = (v | (v >> 2)) & 0x10c30c30c30c30c3ULL;
				v  = (v | (v >> 4)) & 0x100f00f00f00f00fULL;
				v  = (v | (v >> 8)) & 0x1f0000ff0000ffULL;
				v  = (v | (v >> 16)) & 0x1f00000000ffffULL;
				v  = (v | (v >> 32)) & 0x1fffffULL;
				return static_cast<coor_t>(v);
			}
		}

		/**
		 * @brief interleave coords into one Morton code m
		 *  m = spread(x)     | spread(y) << 1 | spread(z) << 2
		 *      bits 0, D, ...  bits 1, ...    bits 2, ...
		 *
		 * @param coord
		 * @return constexpr code_t
		 */
		static constexpr code_t encode(std::array<coor_t, D> coord) noexcept {
			code_t m = 0;
			for (int d = 0; d < D; d++)
				m |= spread(coord[d]) << d;
			return m;
		}

		static constexpr code_t encode(coor_t x) noexcept
		  requires(D == 1)
		{ return x; }

		static constexpr code_t encode(coor_t x, coor_t y) noexcept
		  requires(D == 2)
		{ return spread(x) | (spread(y) << 1); }

		static constexpr code_t encode(coor_t x, coor_t y, coor_t z) noexcept
		  requires(D == 3)
		{ return spread(x) | (spread(y) << 1) | (spread(z) << 2); }


		/**
		 * @brief decode Morton code back to coordinates
		 *
		 * @param m (Morton code)
		 * @return constexpr std::array<coor_t, D>
		 */
		static constexpr std::array<coor_t, D> decode(code_t m) noexcept {
			std::array<coor_t, D> coord;
			for (int d = 0; d < D; d++)
				coord[d] = squeeze(m >> d);
			return coord;
		}
	};
}    // namespace dacti::tree
