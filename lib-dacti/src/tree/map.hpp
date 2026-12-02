#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

#include "algebra.hpp"

namespace dacti::tree {

	// ===== Ship a field's cells between ranks ====================================
	// before: owned cells; after: room for the arrivals; width: bytes per cell
	// (Migration::apply_bytes)
	// =============================================================================
	using ship_t = std::function<void(const void *before, void *after, size_t width)>;

	// ===== Field map: carries the fields through the tree's changes ===============
	// Adapt: prolong/restrict every registered field along the recorded events.
	// Repartition: pack owned cells before the new layout, unpack arrivals after.
	// =============================================================================
	template<int ND>
	struct FieldMap {
		static constexpr int NC = 1 << ND;    // number of children

	private:
		enum class Op : uint8_t {
			freeze,
			refine,
			coarse
		};

		struct Event {
			idtype index;    // old leaf index (first sibling for coarsen)
			Op op;           // tree mutation operation
		};

		// ----- recorded tree mutation events per pass ----------------------------
		std::vector<Event> _events;

		// ----- one entry per registered field ------------------------------------
		// remap	the field along the recorded events
		// pack		gather its owned cells into a buffer, before the mesh changes
		// unpack	ship the buffer and scatter the arrivals into the new owned cells
		// -------------------------------------------------------------------------
		using cells_t = std::span<const idtype>;
		struct Field {
			std::function<void(const std::vector<Event> &, idtype /*new tree size*/)> remap;
			std::function<void(cells_t, idtype /*tree size*/)> pack;
			std::function<void(cells_t, size_t /*n_arrive*/, const ship_t &)> unpack;
		};
		std::vector<Field> _fields;

		// ----- new leaf count after the current pass --------------
		idtype _new_size = 0;

	public:
		// ----- Prolong operations ----------------------------------------------------
		// Append the NC children of old[i], in the order Node::children makes them:
		// child c lies in the upper half along dimension d when bit d of c is set.
		// -----------------------------------------------------------------------------

		// all children inherit the parent value
		template<typename T>
		static void prolong_copy(const std::vector<T> &old, idtype i, std::vector<T> &out) {
			for (int c = 0; c < NC; ++c)
				out.push_back(old[i]);
		}

		// reconstruct children's value using the parent's limited gradient
		template<typename T, typename S>
		static auto prolong_linear(const std::vector<S> &increments) {
			return [&increments](const std::vector<T> &old, idtype i, std::vector<T> &out) {
				const S &delta = increments[i];
				for (int c = 0; c < NC; ++c) {
					T child = old[i];
					for (int d = 0; d < ND; ++d) {
						if (c & (1 << d))
							child += delta[d];
						else
							child -= delta[d];
					}
					out.push_back(child);
				}
			};
		}

		// ----- Restrict operations ---------------------------------------------------
		// Return the value of the parent formed from the NC siblings old[i, i + NC).
		// -----------------------------------------------------------------------------

		// equal-volume siblings: volume-weighted average is a plain mean
		template<typename T>
		static T restrict_mean(const std::vector<T> &old, idtype i) {
			T sum{};
			for (int c = 0; c < NC; ++c)
				sum += old[i + c];
			return sum / static_cast<scalar>(NC);
		}

		// the first sibling's value, for fields the siblings share by construction
		// (a group only merges when every sibling agrees)
		template<typename T>
		static T restrict_first(const std::vector<T> &old, idtype i) {
			return old[i];
		}

		// the largest sibling value: a merged cell takes the most demanding of them
		template<typename T>
		static T restrict_max(const std::vector<T> &old, idtype i) {
			T hi = old[i];
			for (int c = 1; c < NC; ++c) hi = std::max(hi, old[i + c]);
			return hi;
		}

		// ----- add fields --------------------------------------------------------
		// An empty field means "not in use" and is skipped; its owner sizes it later.
		// -------------------------------------------------------------------------
		template<typename T, typename Prolong, typename Restrict>
		void add(std::vector<T> &data,    // raw field data
		         Prolong prolong,         // prolong function
		         Restrict restrict) {     // restrict function
			static_assert(std::is_trivially_copyable_v<T>, "migrated cells ship as bytes");

			// what pack() gathered, until unpack(); `in_use` is the pack-time verdict
			struct Bag {
				std::vector<T> cells;
				bool in_use = false;
			};
			auto bag = std::make_shared<Bag>();

			_fields.push_back(Field{
			    .remap =
			        [&data, prolong, restrict](const std::vector<Event> &events,
			                                   idtype new_tree_size) {
				        if (data.empty()) return;

				        std::vector<T> data_new;
				        data_new.reserve(static_cast<size_t>(new_tree_size));
				        for (const Event &event: events) {
					        switch (event.op) {
						        case Op::freeze:
							        data_new.push_back(data[event.index]);
							        break;
						        case Op::refine:
							        prolong(data, event.index, data_new);
							        break;
						        case Op::coarse:
							        data_new.push_back(restrict(data, event.index));
							        break;
					        }
				        }
				        data = std::move(data_new);
			        },

			    // sized to the tree means in use; must agree across ranks (ship() is
			    // collective)
			    .pack =
			        [&data, bag](cells_t own, idtype tree_size) {
				        bag->in_use = static_cast<idtype>(data.size()) == tree_size;
				        assert((bag->in_use || data.empty()) && "a field neither sized to the tree nor empty");
				        bag->cells.clear();
				        if (!bag->in_use) return;
				        bag->cells.reserve(own.size());
				        for (const idtype i: own) bag->cells.push_back(data[i]);
			        },

			    .unpack =
			        [&data, bag](cells_t own, size_t n_arrive, const ship_t &ship) {
				        if (!bag->in_use) return;
				        std::vector<T> arrived(n_arrive);
				        ship(bag->cells.data(), arrived.data(), sizeof(T));
				        assert(arrived.size() == own.size() && "arrivals do not fit the owned cells");
				        for (size_t c = 0; c < own.size(); c++) data[own[c]] = arrived[c];
				        bag->cells = {};
			        },
			});
		}

		// ----- apply the fields mappings -------------------------------------------
		void apply() {
			for (auto &f: _fields)
				f.remap(_events, _new_size);
			_events.clear();
		}

		// ----- carry the fields through a repartition -----------------------------
		// pack() before the new layout (owned cells in index order), unpack() after;
		// the owners resize the fields in between.
		// ---------------------------------------------------------------------------
		void pack(cells_t own, idtype tree_size) {
			for (auto &f: _fields) f.pack(own, tree_size);
		}
		void unpack(cells_t own, size_t n_arrive, const ship_t &ship) {
			for (auto &f: _fields) f.unpack(own, n_arrive, ship);
		}

		// ----- record tree mutation events -----------------------------------------
		void begin(idtype n) {
			_events.clear();
			_events.reserve(static_cast<size_t>(n));
			_new_size = 0;
		}
		void on_freeze(idtype i) {
			_events.push_back({i, Op::freeze});
			_new_size += 1;
		}
		void on_refine(idtype i) {
			_events.push_back({i, Op::refine});
			_new_size += NC;
		}
		void on_coarse(idtype i) {
			_events.push_back({i, Op::coarse});
			_new_size += 1;
		}
	};
}    // namespace dacti::tree
