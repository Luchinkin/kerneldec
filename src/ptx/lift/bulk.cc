// Recreated from the PTX ISA 9.5 documentation; tensor overrides are not executed
// on hardware (require sm_107f).
#include "families.hh"
#include "memory.hh"

#include "../target.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr auto word = shift_amount;
		constexpr scalar_type b16{ type_class::bit, 16 };
		constexpr scalar_type b32{ type_class::bit, 32 };
		constexpr scalar_type b64{ type_class::bit, 64 };
		constexpr scalar_type u32{ type_class::unsigned_integer, 32 };
		constexpr scalar_type s32{ type_class::signed_integer, 32 };
		constexpr scalar_type s64{ type_class::signed_integer, 64 };
		constexpr scalar_type u64{ type_class::unsigned_integer, 64 };
		constexpr scalar_type f16{ type_class::floating_point, 16 };
		constexpr scalar_type bf16{ type_class::brain_float, 16 };
		constexpr scalar_type f32{ type_class::floating_point, 32 };
		constexpr scalar_type f64{ type_class::floating_point, 64 };
		constexpr scalar_type predicate_type{ type_class::predicate, 1 };

		// Shared window addresses use read_memory_address instead of the address role.
		constexpr operand_role address_word_roles[]{ address, word };
		constexpr operand_role word_roles[]{ word };
		constexpr operand_role address_roles[]{ address };

		// Higher ranks narrow the target set: sm_107f lies in the sm_100f family.
		constexpr std::string_view relaxed_targets[]{ "sm_90a", "sm_100f", "sm_110f" };
		constexpr std::string_view blackwell_targets[]{
		    "sm_100a", "sm_101a", "sm_110a", "sm_100f", "sm_110f" };
		constexpr std::string_view cluster_wide_targets[]{ "sm_100a", "sm_100f" };
		constexpr std::string_view sm107f_targets[]{ "sm_107f" };
		constexpr std::string_view replace_targets[]{ "sm_90a", "sm_100a", "sm_101a",
		    "sm_110a", "sm_120a", "sm_100f", "sm_110f", "sm_120f" };
		constexpr std::string_view atomicity_targets[]{
		    "sm_100a", "sm_101a", "sm_110a", "sm_120a", "sm_100f", "sm_110f", "sm_120f" };
		constexpr std::string_view allocation_targets[]{
		    "sm_90a", "sm_100f", "sm_110f", "sm_120f" };
		constexpr std::string_view swizzle_96_targets[]{ "sm_103a", "sm_107a" };

		struct requirement
		{
			isa_version version{ 8, 0 };
			unsigned architecture{ 90 };
			std::span<const std::string_view> targets{};
			int rank{};

			void need( isa_version value )
			{
				version = std::max( version, value );
			}

			void within( std::span<const std::string_view> value, int value_rank )
			{
				if ( value_rank > rank )
				{
					targets = value;
					rank = value_rank;
				}
			}
		};

		// Forms outside the sm_120 family are doc-derived.
		bool runnable_on_sm120( const requirement& value )
		{
			if ( value.architecture > 120 )
			{
				return false;
			}
			return value.targets.empty()
			    || std::ranges::any_of( value.targets, []( std::string_view name )
			        { return name.starts_with( "sm_120" ); } );
		}

		bool allows_attributes( tensor_mode mode, bulk_multicast multicast )
		{
			return ( mode == tensor_mode::implicit_tile || mode == tensor_mode::tile )
			    && ( multicast == bulk_multicast::none
			        || multicast == bulk_multicast::cluster_32b );
		}

		constexpr type_set exactly( scalar_type type )
		{
			return { class_bit( type.kind ), type.bits, type.bits };
		}

		constexpr std::array<std::string_view, 8> reduction_names{
		    ".add", ".min", ".max", ".inc", ".dec", ".and", ".or", ".xor" };
		constexpr std::array<std::string_view, 5> scope_names{
		    "", ".cta", ".cluster", ".gpu", ".sys" };
		constexpr std::array<std::string_view, 7> report_names{ "",
		    ".mbarrier::report::disabled",
		    ".mbarrier::report::validity::per_16bytes::80000000",
		    ".mbarrier::report::validity::per_16bytes::8000",
		    ".mbarrier::report::validity::per_16bytes::80",
		    ".mbarrier::report::validity::per_16bytes::8",
		    ".mbarrier::report::validity::per_element::ff" };
		constexpr std::array<std::string_view, 4> multicast_names{ "",
		    ".multicast::cluster", ".multicast::cluster::16b", ".multicast::cluster::32b" };
		constexpr std::array<std::string_view, 9> mode_names{ "", ".tile", ".tile::gather4",
		    ".tile::scatter4", ".im2col", ".im2col::w", ".im2col::w::128",
		    ".im2col_no_offs", ".im2col_no_offs::w" };
		constexpr std::string_view complete_tx = ".mbarrier::complete_tx::bytes";

		std::string dimension_name( std::size_t dimensions )
		{
			return "." + std::to_string( dimensions ) + "d";
		}

		struct reduce_entry
		{
			bulk_reduction operation{};
			bool no_flush{};
			scalar_type type;
		};

		// PTX ISA 9.7.10.28.4.2, the .redOp/element-type tables. .f16/.bf16 add requires
		// .noftz; add.f32 is add.noftz.f32 by definition.
		constexpr auto global_entries = []
		{
			using enum bulk_reduction;
			return std::array{ reduce_entry{ add, false, u32 },
			    reduce_entry{ add, false, s32 }, reduce_entry{ add, false, u64 },
			    reduce_entry{ add, false, f32 }, reduce_entry{ add, false, f64 },
			    reduce_entry{ add, true, f16 }, reduce_entry{ add, true, bf16 },
			    reduce_entry{ add, true, f32 }, reduce_entry{ minimum, false, u32 },
			    reduce_entry{ minimum, false, s32 },
			    reduce_entry{ minimum, false, u64 },
			    reduce_entry{ minimum, false, s64 },
			    reduce_entry{ minimum, false, f16 },
			    reduce_entry{ minimum, false, bf16 },
			    reduce_entry{ maximum, false, u32 },
			    reduce_entry{ maximum, false, s32 },
			    reduce_entry{ maximum, false, u64 },
			    reduce_entry{ maximum, false, s64 },
			    reduce_entry{ maximum, false, f16 },
			    reduce_entry{ maximum, false, bf16 },
			    reduce_entry{ increment, false, u32 },
			    reduce_entry{ decrement, false, u32 },
			    reduce_entry{ bitwise_and, false, b32 },
			    reduce_entry{ bitwise_and, false, b64 },
			    reduce_entry{ bitwise_or, false, b32 },
			    reduce_entry{ bitwise_or, false, b64 },
			    reduce_entry{ bitwise_xor, false, b32 },
			    reduce_entry{ bitwise_xor, false, b64 } };
		}();

		constexpr auto cluster_entries = []
		{
			using enum bulk_reduction;
			return std::array{ reduce_entry{ add, false, u32 },
			    reduce_entry{ add, false, s32 }, reduce_entry{ add, false, u64 },
			    reduce_entry{ minimum, false, u32 },
			    reduce_entry{ minimum, false, s32 },
			    reduce_entry{ maximum, false, u32 },
			    reduce_entry{ maximum, false, s32 },
			    reduce_entry{ increment, false, u32 },
			    reduce_entry{ decrement, false, u32 },
			    reduce_entry{ bitwise_and, false, b32 },
			    reduce_entry{ bitwise_or, false, b32 },
			    reduce_entry{ bitwise_xor, false, b32 } };
		}();

		std::span<const reduce_entry> entries_of( bulk_route route )
		{
			if ( route == bulk_route::cluster_from_cta )
			{
				return cluster_entries;
			}
			return global_entries;
		}

		constexpr std::uint32_t missing = 0xffffffffu;

		// Key extents: copies (route, semantics, report, multicast, hint, ignore_oob,
		// cp_mask), reductions (destination, scope, hint, entry), tensor copies (route,
		// dimension, mode, report, multicast, cta_group, hint), tensor reductions (operation,
		// dimension, mode, hint), tensor prefetches (dimension, mode, hint) and
		// tensormap.replace (field, allocation, space).
		constexpr std::size_t copy_keys = 4 * 6 * 7 * 4 * 2 * 2 * 2;
		constexpr std::size_t reduce_keys = 2 * 5 * 2 * global_entries.size();
		constexpr std::size_t tensor_keys = 3 * 5 * 9 * 7 * 4 * 3 * 2;
		constexpr std::size_t tensor_reduce_keys = 8 * 5 * 4 * 2;
		constexpr std::size_t tensor_prefetch_keys = 5 * 6 * 3;
		constexpr std::size_t replace_keys = 12 * 4 * 3;

		struct tables
		{
			std::vector<std::string> names;
			std::vector<instruction_rule> rules;
			std::vector<std::uint32_t> copy
			    = std::vector<std::uint32_t>( copy_keys, missing );
			std::vector<std::uint32_t> reduce
			    = std::vector<std::uint32_t>( reduce_keys, missing );
			std::vector<std::uint32_t> tensor
			    = std::vector<std::uint32_t>( tensor_keys, missing );
			std::vector<std::uint32_t> tensor_reduce
			    = std::vector<std::uint32_t>( tensor_reduce_keys, missing );
			std::vector<std::uint32_t> tensor_prefetch
			    = std::vector<std::uint32_t>( tensor_prefetch_keys, missing );
			std::vector<std::uint32_t> replace
			    = std::vector<std::uint32_t>( replace_keys, missing );
			std::uint32_t prefetch{};
			std::uint32_t commit{};
			std::array<std::uint32_t, 3> wait{};
			std::array<std::uint32_t, 4> fence{};
			std::array<std::uint32_t, 8> tensormap_fence{};
			std::array<std::uint32_t, 4> store{};
			std::array<std::uint32_t, 4> tensormap_copy{};
			std::array<std::uint32_t, 6> query{};

			std::uint32_t add( std::string name, std::span<const operand_role> roles,
			    requirement need, type_set types = {} )
			{
				names.push_back( std::move( name ) );
				rules.push_back( { {}, types, roles, need.version,
				    need.architecture, need.targets, !runnable_on_sm120( need ) } );
				return static_cast<std::uint32_t>( rules.size() - 1 );
			}

			// Optional suffixes share the base key and occupy consecutive rows.
			std::uint32_t add_tensor( std::string name, requirement need,
			    std::size_t dimension, tensor_mode mode,
			    bulk_multicast multicast = bulk_multicast::none )
			{
				const auto index = add( std::move( name ), address_roles, need );
				need.need( { 9, 4 } );
				need.within( sm107f_targets, 4 );
				const auto append_suffix = [ & ]( std::string_view suffix )
				{
					std::string spelling;
					spelling.reserve( names.back().size() + suffix.size() );
					spelling += names.back();
					spelling += suffix;
					add( std::move( spelling ), address_roles, need );
				};
				append_suffix( ".override::global_address" );
				if ( allows_attributes( mode, multicast ) )
				{
					append_suffix( dimension == 0
					        ? ".override::global_dim"
					        : ".override::global_dim_stride" );
				}
				return index;
			}
		};

		std::size_t copy_key( std::size_t route, std::size_t semantics, std::size_t report,
		    std::size_t multicast, std::size_t hint, std::size_t ignore, std::size_t mask )
		{
			return ( ( ( ( ( route * 6 + semantics ) * 7 + report ) * 4 + multicast )
			                 * 2
			             + hint )
			               * 2
			           + ignore )
			    * 2
			    + mask;
		}

		std::size_t reduce_key(
		    std::size_t cluster, std::size_t scope, std::size_t hint, std::size_t entry )
		{
			return ( ( cluster * 5 + scope ) * 2 + hint ) * global_entries.size()
			    + entry;
		}

		std::size_t tensor_key( std::size_t route, std::size_t dimension, std::size_t mode,
		    std::size_t report, std::size_t multicast, std::size_t group, std::size_t hint )
		{
			return ( ( ( ( ( route * 5 + dimension ) * 9 + mode ) * 7 + report ) * 4
			             + multicast )
			               * 3
			           + group )
			    * 2
			    + hint;
		}

		bool im2col_mode( std::size_t mode )
		{
			const auto value = static_cast<tensor_mode>( mode );
			return value == tensor_mode::im2col || value == tensor_mode::im2col_w
			    || value == tensor_mode::im2col_w_128
			    || value == tensor_mode::im2col_no_offs
			    || value == tensor_mode::im2col_no_offs_w;
		}

		// gather4/scatter4 work on 2D tensors, the im2col modes on 3D to 5D ones.
		bool mode_fits( std::size_t mode, std::size_t dimensions )
		{
			const auto value = static_cast<tensor_mode>( mode );
			if ( value == tensor_mode::gather4 || value == tensor_mode::scatter4 )
			{
				return dimensions == 2;
			}
			return !im2col_mode( mode ) || dimensions >= 3;
		}

		void add_report( requirement& need, std::size_t report, std::size_t multicast )
		{
			if ( report != 0 || multicast == 3 )
			{
				need.need( { 9, 4 } );
				need.within( sm107f_targets, 4 );
			}
			if ( multicast == 2 )
			{
				need.need( { 9, 4 } );
			}
		}

		// PTX ISA 9.7.10.28.4.1: cp.async.bulk routes and qualifier restrictions.
		void add_copies( tables& result )
		{
			constexpr std::array<std::string_view, 4> routes{ ".shared::cluster.global",
			    ".shared::cta.global", ".global.shared::cta",
			    ".shared::cluster.shared::cta" };
			for ( std::size_t route = 0; route < 4; ++route )
			{
				const auto kind = static_cast<bulk_route>( route );
				for ( std::size_t semantics = 0; semantics < 6; ++semantics )
				{
					if ( kind == bulk_route::cluster_from_cta && semantics > 3 )
					{
						continue;
					}
					for ( std::size_t report = 0; report < 7; ++report )
					{
						for ( std::size_t multicast = 0; multicast < 4;
						    ++multicast )
						{
							for ( std::size_t hint = 0; hint < 2;
							    ++hint )
							{
								for ( std::size_t ignore = 0;
								    ignore < 2; ++ignore )
								{
									for ( std::size_t mask = 0;
									    mask < 2; ++mask )
									{
										const bool
										    from_global
										    = kind
										        == bulk_route::
										            cluster_from_global
										    || kind
										        == bulk_route::
										            cta_from_global;
										if (
										    ( report != 0
										        && !from_global )
										    || ( multicast
										            != 0
										        && kind
										            != bulk_route::
										                cluster_from_global )
										    || ( hint != 0
										        && kind
										            == bulk_route::
										                cluster_from_cta )
										    || ( ignore != 0
										        && ( kind
										                != bulk_route::
										                    cta_from_global
										            || report
										                > 1 ) )
										    || ( mask != 0
										        && kind
										            != bulk_route::
										                global_from_cta ) )
										{
											continue;
										}
										requirement need;
										std::string name
										    = "cp.async."
										      "bulk";
										if ( semantics
										    == 1 )
										{
											name
											    += ".we"
											       "ak";
										}
										else if ( semantics
										    > 1 )
										{
											name
											    += ".re"
											       "lax"
											       "ed";
											name += scope_names
											    [ semantics
											        - 1 ];
										}
										if ( semantics
										    != 0 )
										{
											need.need(
											    { 9,
											        3 } );
											need.within(
											    relaxed_targets,
											    1 );
										}
										name += routes
										    [ route ];
										name += kind
										        == bulk_route::
										            global_from_cta
										    ? ".bulk_group"
										    : complete_tx;
										name += report_names
										    [ report ];
										name += multicast_names
										    [ multicast ];
										name += hint != 0
										    ? ".L2::cache_"
										      "hint"
										    : "";
										name += ignore != 0
										    ? ".ignore_oob"
										    : "";
										name += mask != 0
										    ? ".cp_mask"
										    : "";
										name
										    += semantics > 1
										    ? ".b128"
										    : "";
										if ( kind
										    == bulk_route::
										        cta_from_global )
										{
											need.need(
											    { 8,
											        6 } );
										}
										if ( mask != 0 )
										{
											need.need(
											    { 8,
											        6 } );
											need.architecture
											    = 100;
										}
										if ( ignore != 0 )
										{
											need.need(
											    { 9,
											        2 } );
										}
										add_report( need,
										    report,
										    multicast );
										result
										    .copy[ copy_key(
										        route,
										        semantics,
										        report,
										        multicast,
										        hint,
										        ignore,
										        mask ) ]
										    = result.add(
										        std::move(
										            name ),
										        kind
										                == bulk_route::
										                    cluster_from_cta
										            ? std::span<
										                  const operand_role>(
										                  word_roles )
										            : std::span<
										                  const operand_role>(
										                  address_word_roles ),
										        need );
									}
								}
							}
						}
					}
				}
			}
		}

		// PTX ISA 9.7.10.28.4.2: .shared::cluster allows only .cta/.cluster scopes
		// and no cache hint.
		void add_reductions( tables& result )
		{
			for ( std::size_t cluster = 0; cluster < 2; ++cluster )
			{
				const auto entries = cluster != 0
				    ? std::span<const reduce_entry>( cluster_entries )
				    : std::span<const reduce_entry>( global_entries );
				for ( std::size_t scope = 0; scope < 5; ++scope )
				{
					if ( cluster != 0 && scope > 2 )
					{
						continue;
					}
					for ( std::size_t hint = 0; hint < 2; ++hint )
					{
						if ( cluster != 0 && hint != 0 )
						{
							continue;
						}
						for ( std::size_t index = 0; index < entries.size();
						    ++index )
						{
							const auto& entry = entries[ index ];
							requirement need;
							std::string name = "cp.reduce.async.bulk";
							if ( scope != 0 )
							{
								name += ".relaxed";
								name += scope_names[ scope ];
								need.need( { 9, 3 } );
							}
							name += cluster != 0
							    ? ".shared::cluster.shared::cta."
							      "mbarrier::complete_tx::bytes"
							    : ".global.shared::cta.bulk_group";
							name += hint != 0 ? ".L2::cache_hint" : "";
							name += reduction_names[ static_cast<
							    std::size_t>( entry.operation ) ];
							name += entry.no_flush ? ".noftz" : "";
							if ( entry.no_flush && entry.type == f32 )
							{
								need.need( { 9, 4 } );
							}
							result.reduce[ reduce_key(
							    cluster, scope, hint, index ) ]
							    = result.add( std::move( name ),
							        cluster != 0
							            ? std::span<const operand_role>(
							                  word_roles )
							            : std::span<const operand_role>(
							                  address_word_roles ),
							        need, exactly( entry.type ) );
						}
					}
				}
			}
		}

		// PTX ISA 9.7.10.28.5.3: gather4 and im2col::w require sm_100 for
		// .shared::cta but sm_100a/sm_100f for .shared::cluster.
		void add_tensor_copies( tables& result )
		{
			for ( std::size_t route = 0; route < 3; ++route )
			{
				const bool store = route == 2;
				for ( std::size_t dimension = 0; dimension < 5; ++dimension )
				{
					for ( std::size_t mode = 0; mode < 9; ++mode )
					{
						const auto kind = static_cast<tensor_mode>( mode );
						const bool store_mode
						    = kind == tensor_mode::implicit_tile
						    || kind == tensor_mode::tile
						    || kind == tensor_mode::scatter4
						    || kind == tensor_mode::im2col_no_offs
						    || kind == tensor_mode::im2col_no_offs_w;
						const bool load_mode
						    = kind == tensor_mode::implicit_tile
						    || kind == tensor_mode::tile
						    || kind == tensor_mode::gather4
						    || kind == tensor_mode::im2col
						    || kind == tensor_mode::im2col_w
						    || kind == tensor_mode::im2col_w_128;
						if ( ( store ? !store_mode : !load_mode )
						    || !mode_fits( mode, dimension + 1 ) )
						{
							continue;
						}
						for ( std::size_t report = 0; report < 7; ++report )
						{
							for ( std::size_t multicast = 0;
							    multicast < 4; ++multicast )
							{
								for ( std::size_t group = 0;
								    group < 3; ++group )
								{
									for ( std::size_t hint = 0;
									    hint < 2; ++hint )
									{
										if ( store
										    && ( report != 0
										        || multicast
										            != 0
										        || group
										            != 0 ) )
										{
											continue;
										}
										if ( route == 1
										    && multicast
										        != 0 )
										{
											continue;
										}
										requirement need;
										std::string name
										    = "cp.async."
										      "bulk.tensor"
										    + dimension_name(
										        dimension
										        + 1 );
										name += route == 0
										    ? ".shared::"
										      "cluster."
										      "global"
										    : route == 1
										    ? ".shared::"
										      "cta.global"
										    : ".global."
										      "shared::cta";
										name += mode_names
										    [ mode ];
										name += store
										    ? ".bulk_group"
										    : complete_tx;
										name += report_names
										    [ report ];
										name += multicast_names
										    [ multicast ];
										name += group == 0
										    ? ""
										    : group == 1
										    ? ".cta_group::"
										      "1"
										    : ".cta_group::"
										      "2";
										name += hint != 0
										    ? ".L2::cache_"
										      "hint"
										    : "";
										if ( route == 1 )
										{
											need.need(
											    { 8,
											        6 } );
										}
										if ( kind
										        == tensor_mode::
										            gather4
										    || kind
										        == tensor_mode::
										            im2col_w )
										{
											need.need(
											    { 8,
											        6 } );
											if ( route
											    == 1 )
											{
												need.architecture
												    = 100;
											}
											else
											{
												need.within(
												    cluster_wide_targets,
												    3 );
											}
										}
										if ( kind
										        == tensor_mode::
										            scatter4
										    || kind
										        == tensor_mode::
										            im2col_w_128
										    || group != 0 )
										{
											need.need(
											    { 8,
											        6 } );
											need.within(
											    blackwell_targets,
											    2 );
										}
										if ( kind
										    == tensor_mode::
										        im2col_no_offs_w )
										{
											need.need(
											    { 9,
											        4 } );
											need.within(
											    sm107f_targets,
											    4 );
										}
										add_report( need,
										    report,
										    multicast );
										result.tensor
										    [ tensor_key(
										        route,
										        dimension,
										        mode,
										        report,
										        multicast,
										        group,
										        hint ) ]
										    = result.add_tensor(
										        std::move(
										            name ),
										        need,
										        dimension,
										        kind,
										        static_cast<
										            bulk_multicast>(
										            multicast ) );
									}
								}
							}
						}
					}
				}
			}
		}

		constexpr std::array<tensor_mode, 4> reduce_modes{ tensor_mode::implicit_tile,
		    tensor_mode::tile, tensor_mode::im2col_no_offs, tensor_mode::im2col_no_offs_w };
		constexpr std::array<tensor_mode, 6> prefetch_modes{ tensor_mode::implicit_tile,
		    tensor_mode::tile, tensor_mode::gather4, tensor_mode::im2col,
		    tensor_mode::im2col_w, tensor_mode::im2col_w_128 };

		template <std::size_t count>
		std::size_t mode_index(
		    const std::array<tensor_mode, count>& modes, tensor_mode mode )
		{
			return static_cast<std::size_t>(
			    std::ranges::find( modes, mode ) - modes.begin() );
		}

		// PTX ISA 9.7.10.28.5.4-5.
		void add_tensor_reductions_and_prefetches( tables& result )
		{
			for ( std::size_t operation = 0; operation < 8; ++operation )
			{
				for ( std::size_t dimension = 0; dimension < 5; ++dimension )
				{
					for ( std::size_t mode = 0; mode < reduce_modes.size();
					    ++mode )
					{
						const auto kind = static_cast<std::size_t>(
						    reduce_modes[ mode ] );
						if ( !mode_fits( kind, dimension + 1 ) )
						{
							continue;
						}
						for ( std::size_t hint = 0; hint < 2; ++hint )
						{
							requirement need;
							if ( reduce_modes[ mode ]
							    == tensor_mode::im2col_no_offs_w )
							{
								need.need( { 9, 4 } );
								need.within( sm107f_targets, 4 );
							}
							result.tensor_reduce
							    [ ( ( operation * 5 + dimension ) * 4
							          + mode )
							            * 2
							        + hint ]
							    = result.add_tensor(
							        "cp.reduce.async.bulk.tensor"
							            + dimension_name(
							                dimension + 1 )
							            + ".global.shared::cta"
							            + std::string( reduction_names
							                    [ operation ] )
							            + std::string(
							                mode_names[ kind ] )
							            + ".bulk_group"
							            + ( hint != 0
							                    ? ".L2::cache_hint"
							                    : "" ),
							        need, dimension,
							        reduce_modes[ mode ] );
						}
					}
				}
			}
			for ( std::size_t dimension = 0; dimension < 5; ++dimension )
			{
				for ( std::size_t mode = 0; mode < prefetch_modes.size(); ++mode )
				{
					const auto kind
					    = static_cast<std::size_t>( prefetch_modes[ mode ] );
					if ( !mode_fits( kind, dimension + 1 ) )
					{
						continue;
					}
					for ( std::size_t hint = 0; hint < 3; ++hint )
					{
						requirement need;
						if ( prefetch_modes[ mode ] == tensor_mode::gather4
						    || prefetch_modes[ mode ]
						        == tensor_mode::im2col_w
						    || prefetch_modes[ mode ]
						        == tensor_mode::im2col_w_128 )
						{
							need.need( { 8, 6 } );
							need.within( blackwell_targets, 2 );
						}
						if ( hint == 2 )
						{
							need.need( { 9, 4 } );
							need.within( sm107f_targets, 4 );
						}
						result.tensor_prefetch[ ( dimension * 6 + mode ) * 3
						    + hint ]
						    = result.add_tensor(
						        "cp.async.bulk.prefetch.tensor"
						            + dimension_name( dimension + 1 )
						            + ".L2.global"
						            + std::string( mode_names[ kind ] )
						            + ( hint == 1       ? ".L2::cache_hint"
						                    : hint == 2 ? ".L2::evict_last"
						                                : "" ),
						        need, dimension, prefetch_modes[ mode ] );
					}
				}
			}
		}

		constexpr std::array<std::string_view, 12> field_names{ ".rank", ".box_dim",
		    ".global_dim", ".global_stride", ".element_stride", ".elemtype",
		    ".interleave_layout", ".swizzle_mode", ".swizzle_atomicity", ".fill_mode",
		    ".global_address", "" };
		constexpr std::array<std::string_view, 4> allocation_names{
		    "", ".alloc_small", ".alloc_large", ".alloc_same" };
		constexpr std::array<std::string_view, 6> tensormap_spaces{
		    "", ".global", ".shared::cta", ".const", ".param", ".param::entry" };

		bool wide_field( tensormap_field field )
		{
			return field == tensormap_field::global_address
			    || field == tensormap_field::global_stride;
		}

		// PTX ISA 9.7.10.29 and .30, 9.7.15.17, 9.7.10.14 and 9.7.10.28.6.2.
		void add_tensormaps( tables& result )
		{
			for ( std::size_t field = 0; field < field_names.size(); ++field )
			{
				const auto kind = static_cast<tensormap_field>( field );
				for ( std::size_t allocation = 0; allocation < 4; ++allocation )
				{
					if ( ( allocation != 0
					         && kind != tensormap_field::global_address
					         && kind != tensormap_field::alloc_class )
					    || ( kind == tensormap_field::alloc_class
					        && ( allocation == 0 || allocation == 3 ) ) )
					{
						continue;
					}
					for ( std::size_t space = 0; space < 3; ++space )
					{
						requirement need;
						need.need( { 8, 3 } );
						need.within( replace_targets, 1 );
						if ( kind == tensormap_field::swizzle_atomicity )
						{
							need.need( { 8, 6 } );
							need.within( atomicity_targets, 2 );
						}
						if ( allocation != 0 )
						{
							need.need( { 9, 5 } );
							need.within( allocation_targets, 3 );
						}
						const bool typed
						    = kind != tensormap_field::alloc_class;
						result.replace[ ( field * 4 + allocation ) * 3
						    + space ] = result.add( "tensormap.replace.tile"
						        + std::string( field_names[ field ] )
						        + std::string(
						            allocation_names[ allocation ] )
						        + std::string( tensormap_spaces[ space ] )
						        + ".b1024",
						    space == 2 ? std::span<const operand_role>()
						               : std::span<const operand_role>(
						                     address_roles ),
						    need,
						    typed
						        ? exactly( wide_field( kind ) ? b64 : b32 )
						        : type_set{} );
					}
				}
			}
			for ( std::size_t space = 0; space < tensormap_spaces.size(); ++space )
			{
				requirement need;
				need.need( { 9, 5 } );
				need.within( allocation_targets, 3 );
				result.query[ space ] = result.add(
				    "tensormap.query.alloc_class_large"
				        + std::string( tensormap_spaces[ space ] ) + ".b1024",
				    space >= 4 ? std::span<const operand_role>{} : address_roles,
				    need );
			}
			for ( std::size_t scope = 1; scope < 5; ++scope )
			{
				requirement need;
				need.need( { 8, 3 } );
				result.tensormap_copy[ scope - 1 ] = result.add(
				    "tensormap.cp_fenceproxy.global.shared::cta.tensormap::"
				    "generic.release"
				        + std::string( scope_names[ scope ] ) + ".sync.aligned",
				    address_roles, need );
				result.tensormap_fence[ scope - 1 ]
				    = result.add( "fence.proxy.tensormap::generic.release"
				            + std::string( scope_names[ scope ] ),
				        {}, need );
				result.tensormap_fence[ 3 + scope ]
				    = result.add( "fence.proxy.tensormap::generic.acquire"
				            + std::string( scope_names[ scope ] ),
				        address_roles, need );
			}
			for ( std::size_t weak = 0; weak < 2; ++weak )
			{
				for ( std::size_t shared = 0; shared < 2; ++shared )
				{
					requirement need;
					need.need( { 8, 6 } );
					need.architecture = 100;
					result.store[ weak * 2 + shared ] = result.add(
					    std::string( "st.bulk" ) + ( weak != 0 ? ".weak" : "" )
					        + ( shared != 0 ? ".shared::cta" : "" ),
					    shared != 0
					        ? std::span<const operand_role>()
					        : std::span<const operand_role>( address_roles ),
					    need );
				}
			}
		}

		tables build()
		{
			tables result;
			add_copies( result );
			add_reductions( result );
			const requirement base;
			result.prefetch = result.add(
			    "cp.async.bulk.prefetch.L2.global", address_word_roles, base );
			result.add( "cp.async.bulk.prefetch.L2.global.L2::cache_hint",
			    address_word_roles, base );
			requirement evict_last;
			evict_last.need( { 9, 4 } );
			evict_last.within( sm107f_targets, 4 );
			result.add( "cp.async.bulk.prefetch.L2.global.L2::evict_last",
			    address_word_roles, evict_last );
			result.commit = result.add( "cp.async.bulk.commit_group", {}, base );
			result.wait[ 0 ] = result.add( "cp.async.bulk.wait_group", {}, base );
			result.wait[ 1 ] = result.add( "cp.async.bulk.wait_group.read", {}, base );
			requirement restricted;
			restricted.need( { 9, 5 } );
			restricted.architecture = 100;
			result.wait[ 2 ]
			    = result.add( "cp.async.bulk.wait_group.sync_restrict::proxy::async",
			        {}, restricted );
			constexpr std::array<std::string_view, 4> fences{
			    "", ".global", ".shared::cta", ".shared::cluster" };
			for ( std::size_t index = 0; index < fences.size(); ++index )
			{
				result.fence[ index ] = result.add(
				    "fence.proxy.async" + std::string( fences[ index ] ), {},
				    base );
			}
			add_tensor_copies( result );
			add_tensor_reductions_and_prefetches( result );
			add_tensormaps( result );
			// Bind views only once all names (including inline strings) are stable.
			for ( std::size_t index = 0; index < result.names.size(); ++index )
			{
				result.rules[ index ].mnemonic = result.names[ index ];
			}
			return result;
		}

		const tables& table()
		{
			static const tables value = build();
			return value;
		}

		const instruction_rule* rule_at( std::uint32_t index )
		{
			return &table().rules[ index ];
		}

		std::size_t semantics_index( bulk_semantics semantics, atomic_scope scope )
		{
			switch ( semantics )
			{
			case bulk_semantics::weak:
				return 1;
			case bulk_semantics::relaxed:
				return 1 + static_cast<std::size_t>( scope );
			default:
				return 0;
			}
		}

		// Prefer diagnosing invalid .noftz over blaming an otherwise valid type.
		std::size_t reduce_entry_index( const bulk_reduce& value )
		{
			const auto entries = entries_of( value.route );
			std::optional<std::size_t> same_type;
			std::optional<std::size_t> same_modifiers;
			std::optional<std::size_t> same_operation;
			for ( std::size_t index = 0; index < entries.size(); ++index )
			{
				const auto& entry = entries[ index ];
				if ( entry.operation != value.operation )
				{
					continue;
				}
				same_operation = same_operation.value_or( index );
				if ( entry.type == value.type )
				{
					if ( entry.no_flush == value.no_flush )
					{
						return index;
					}
					same_type = same_type.value_or( index );
				}
				if ( entry.no_flush == value.no_flush )
				{
					same_modifiers = same_modifiers.value_or( index );
				}
			}
			if ( value.no_flush && same_type )
			{
				return *same_type;
			}
			return same_modifiers.value_or(
			    same_type.value_or( same_operation.value_or( 0 ) ) );
		}

		std::uint32_t reduce_rule_index( const bulk_reduce& value )
		{
			const bool cluster = value.route == bulk_route::cluster_from_cta;
			const auto scope = static_cast<std::size_t>( value.scope );
			const auto index = table().reduce[ reduce_key( cluster ? 1 : 0, scope,
			    value.hinted ? 1 : 0, reduce_entry_index( value ) ) ];
			if ( index != missing )
			{
				return index;
			}
			return table().reduce[ reduce_key(
			    cluster ? 1 : 0, 0, 0, reduce_entry_index( value ) ) ];
		}

		std::size_t tensor_route_index( bulk_route route )
		{
			return route == bulk_route::cluster_from_global ? 0
			    : route == bulk_route::cta_from_global      ? 1
			                                                : 2;
		}

		std::optional<std::uint64_t> integer_literal( const operand& value )
		{
			const auto* literal = std::get_if<immediate>( &value.value );
			if ( literal == nullptr || literal->kind != literal_kind::integer )
			{
				return std::nullopt;
			}
			return literal->value;
		}

		// A literal size must be a multiple of 16 bytes; other sizes are undefined.
		check_result check_size( const operand& value, std::uint64_t multiple = 16 )
		{
			if ( const auto literal = integer_literal( value );
			    literal && *literal % multiple != 0 )
			{
				return lift_context::failure( value.span,
				    "bulk copy size must be a multiple of "
				        + std::to_string( multiple ) );
			}
			return {};
		}

		ir::bulk_route lower_route( bulk_route value )
		{
			return static_cast<ir::bulk_route>( value );
		}

		ir::atomic_scope lower_scope( atomic_scope value )
		{
			switch ( value )
			{
			case atomic_scope::cta:
				return ir::atomic_scope::block;
			case atomic_scope::cluster:
				return ir::atomic_scope::cluster;
			case atomic_scope::system:
				return ir::atomic_scope::system;
			default:
				return ir::atomic_scope::device;
			}
		}

		ir::bulk_element lower_element( scalar_type type )
		{
			const bool wide = type.bits == 64;
			switch ( type.kind )
			{
			case type_class::bit:
				return wide ? ir::bulk_element::b64 : ir::bulk_element::b32;
			case type_class::unsigned_integer:
				return wide ? ir::bulk_element::u64 : ir::bulk_element::u32;
			case type_class::signed_integer:
				return wide ? ir::bulk_element::s64 : ir::bulk_element::s32;
			case type_class::brain_float:
				return ir::bulk_element::bf16;
			default:
				break;
			}
			if ( type.bits == 16 )
			{
				return ir::bulk_element::f16;
			}
			return wide ? ir::bulk_element::f64 : ir::bulk_element::f32;
		}

		read_result read_exact(
		    lift_context& context, const operand& value, scalar_type type )
		{
			if ( auto checked = context.check_operand( value, exact, type ); !checked )
			{
				return std::unexpected( checked.error() );
			}
			return context.read_operand( value, type.bits );
		}

		read_result read_word( lift_context& context, const operand& value )
		{
			if ( auto checked = context.check_operand( value, word, u32 ); !checked )
			{
				return std::unexpected( checked.error() );
			}
			return context.read_operand( value, 32 );
		}

		std::expected<std::optional<ir::expression_id>, diagnostic> read_optional(
		    lift_context& context, const std::optional<operand>& value, scalar_type type )
		{
			if ( !value )
			{
				return std::nullopt;
			}
			auto read = read_exact( context, *value, type );
			if ( !read )
			{
				return std::unexpected( read.error() );
			}
			return *read;
		}

		std::expected<std::optional<ir::expression_id>, diagnostic> read_barrier(
		    lift_context& context, const std::optional<address_operand>& value )
		{
			if ( !value )
			{
				return std::nullopt;
			}
			auto read = read_memory_address( context, *value, memory_space::shared );
			if ( !read )
			{
				return std::unexpected( read.error() );
			}
			return *read;
		}

		instruction_view tensor_view( std::uint32_t index, const tensor_operand& tensor,
		    tensor_mode mode, bulk_multicast multicast = bulk_multicast::none )
		{
			if ( tensor.global_address )
			{
				// Invalid attribute combinations are diagnosed at the qualifier in lower.
				index += tensor.attributes && allows_attributes( mode, multicast )
				    ? 2u
				    : 1u;
			}
			return { rule_at( index ), {}, 0, { &tensor.map } };
		}

		check_result lower_attributes( lift_context& context,
		    const tensor_attributes& attributes, std::uint8_t dimensions,
		    ir::tensor_attributes& result )
		{
			// Table 35 allows .b8 or .b16 sizes. ptxas 13.5 rejects a mixture
			// of both widths in a single vector.
			const auto bits = context.register_type( attributes.sizes[ 0 ].id ).bits;
			if ( bits != 8 && bits != 16 )
			{
				return lift_context::failure( attributes.sizes[ 0 ].span,
				    "tensor sizes require 8-bit or 16-bit registers" );
			}
			const auto read = [ & ]( const register_operand& value, scalar_type type,
			                      ir::expression_id& output ) -> check_result
			{
				if ( auto checked = context.check_register( value, exact, type );
				    !checked )
				{
					return checked;
				}
				output = context.read_register( value.id );
				return {};
			};
			for ( std::size_t index = 0; index < dimensions; ++index )
			{
				if ( auto checked = read( attributes.sizes[ index ],
				         { type_class::bit, bits }, result.sizes[ index ] );
				    !checked )
				{
					return checked;
				}
			}
			if ( dimensions == 1 )
			{
				return {};
			}
			for ( std::size_t index = 0; index + 1 < dimensions; ++index )
			{
				if ( auto checked = read( attributes.lower_strides[ index ], b32,
				         result.lower_strides[ index ] );
				    !checked )
				{
					return checked;
				}
			}
			return read( attributes.upper_strides, b16, result.upper_strides );
		}

		std::expected<ir::tensor_coordinates, diagnostic> lower_tensor(
		    lift_context& context, const tensor_operand& tensor, std::uint8_t dimensions,
		    tensor_mode mode, bulk_multicast multicast = bulk_multicast::none )
		{
			ir::tensor_coordinates result{ context.read_register( tensor.map.id ),
			    dimensions, tensor.coordinates.count, {} };
			if ( tensor.global_address )
			{
				if ( auto checked
				    = context.check_register( *tensor.global_address, exact, b64 );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
				result.global_address
				    = context.read_register( tensor.global_address->id );
			}
			if ( tensor.attributes )
			{
				if ( !allows_attributes( mode, multicast ) )
				{
					return std::unexpected(
					    diagnostic{ tensor.attributes->qualifier,
					        "tensor attribute overrides require tile mode and "
					        "either no "
					        "multicast or .multicast::cluster::32b" } );
				}
				if ( auto checked = lower_attributes( context, *tensor.attributes,
				         dimensions, result.attributes.emplace() );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
			}
			for ( std::size_t index = 0; index < tensor.coordinates.count; ++index )
			{
				const auto& element = tensor.coordinates.elements[ index ];
				if ( !element.id )
				{
					const auto literal = tensor.coordinate_literals[ index ];
					const auto coordinate = context.read_operand(
					    operand{ literal, element.span }, s32 );
					if ( !coordinate )
					{
						return std::unexpected( coordinate.error() );
					}
					if ( tensor.attributes && literal.value != 0 )
					{
						return std::unexpected( diagnostic{ element.span,
						    "tensor attribute overrides require zero "
						    "coordinates" } );
					}
					result.values[ index ] = *coordinate;
					continue;
				}
				const register_operand coordinate{ *element.id, element.span };
				if ( auto checked
				    = context.check_register( coordinate, exact, s32 );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
				result.values[ index ] = context.read_register( coordinate.id );
			}
			return result;
		}

		// im2col offsets and wHalo/wOffset are 16-bit registers.
		std::expected<ir::tensor_offsets, diagnostic> lower_offsets(
		    lift_context& context, const vector_operand& offsets )
		{
			ir::tensor_offsets result{ offsets.count, {} };
			for ( std::size_t index = 0; index < offsets.count; ++index )
			{
				const auto& element = offsets.elements[ index ];
				const register_operand value{ *element.id, element.span };
				if ( auto checked = context.check_register( value, exact, b16 );
				    !checked )
				{
					return std::unexpected( checked.error() );
				}
				result.values[ index ] = context.read_register( value.id );
			}
			return result;
		}

		bool program_targets(
		    const lift_context& context, std::span<const std::string_view> required )
		{
			return provides_target_features(
			    context.program().header.target, required );
		}

		isa_version program_version( const lift_context& context )
		{
			const auto& header = context.program().header;
			return { header.version_major, header.version_minor };
		}
	}

	std::span<const instruction_rule> bulk_rules()
	{
		return table().rules;
	}

	instruction_view describe( const bulk_copy& value )
	{
		const auto key = [ & ]( std::size_t semantics )
		{
			return copy_key( static_cast<std::size_t>( value.route ), semantics,
			    static_cast<std::size_t>( value.report ),
			    static_cast<std::size_t>( value.multicast ), value.hinted ? 1 : 0,
			    value.ignore_oob ? 1 : 0, value.byte_mask ? 1 : 0 );
		};
		auto index = table().copy[ key( semantics_index( value.semantics, value.scope ) ) ];
		if ( index == missing )
		{
			index = table().copy[ key( 0 ) ];
		}
		const auto* rule = rule_at( index );
		switch ( value.route )
		{
		case bulk_route::global_from_cta:
			return { rule, {}, 0, { &value.destination, &value.size } };
		case bulk_route::cluster_from_cta:
			return { rule, {}, 0, { &value.size } };
		default:
			return { rule, {}, 0, { &value.source, &value.size } };
		}
	}

	lower_result lower( lift_context& context, const bulk_copy& operation )
	{
		if ( auto checked = check_size( operation.size ); !checked )
		{
			return std::unexpected( checked.error() );
		}
		// .shared::cluster.shared::cta copies take only the .cta and .cluster scopes.
		if ( operation.route == bulk_route::cluster_from_cta
		    && ( operation.scope == atomic_scope::gpu
		        || operation.scope == atomic_scope::system ) )
		{
			return lift_context::failure( operation.destination.span,
			    "a .shared::cluster.shared::cta copy supports only the .cta and "
			    ".cluster "
			    "scopes" );
		}
		const bool to_global = operation.route == bulk_route::global_from_cta;
		const bool from_global = operation.route == bulk_route::cluster_from_global
		    || operation.route == bulk_route::cta_from_global;
		const auto destination = read_memory_address( context, operation.destination,
		    to_global ? memory_space::global : memory_space::shared );
		if ( !destination )
		{
			return std::unexpected( destination.error() );
		}
		const auto source = read_memory_address( context, operation.source,
		    from_global ? memory_space::global : memory_space::shared );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		ir::bulk_copy result{ lower_route( operation.route ),
		    static_cast<ir::bulk_semantics>( operation.semantics ),
		    lower_scope( operation.scope ),
		    static_cast<ir::bulk_report>( operation.report ),
		    static_cast<ir::bulk_multicast>( operation.multicast ), *destination, *source,
		    context.read_operand( operation.size, 32 ), std::nullopt, std::nullopt,
		    std::nullopt, std::nullopt, std::nullopt, std::nullopt };
		const auto barrier = read_barrier( context, operation.barrier );
		if ( !barrier )
		{
			return std::unexpected( barrier.error() );
		}
		result.barrier = *barrier;
		if ( operation.ignore_oob )
		{
			// PTX ISA: ignoreBytesLeft/Right are [0, 15]; larger literals are undefined.
			for ( const auto* ignored :
			    { &*operation.ignore_left, &*operation.ignore_right } )
			{
				if ( const auto literal = integer_literal( *ignored );
				    literal && *literal > 15 )
				{
					return lift_context::failure( ignored->span,
					    "ignored byte counts must lie in [0, 15]" );
				}
			}
			const auto left = read_word( context, *operation.ignore_left );
			const auto right = read_word( context, *operation.ignore_right );
			if ( !left || !right )
			{
				return std::unexpected( !left ? left.error() : right.error() );
			}
			result.ignore_left = *left;
			result.ignore_right = *right;
		}
		const auto mask = read_optional( context, operation.cta_mask,
		    operation.multicast == bulk_multicast::cluster_32b ? b32 : b16 );
		const auto policy = read_optional( context, operation.policy, b64 );
		const auto bytes = read_optional( context, operation.byte_mask, b16 );
		if ( !mask || !policy || !bytes )
		{
			return std::unexpected(
			    !mask ? mask.error() : ( !policy ? policy.error() : bytes.error() ) );
		}
		result.cta_mask = *mask;
		result.policy = *policy;
		result.byte_mask = *bytes;
		return result;
	}

	instruction_view describe( const bulk_reduce& value )
	{
		const auto* rule = rule_at( reduce_rule_index( value ) );
		if ( value.route == bulk_route::cluster_from_cta )
		{
			return { rule, { value.type }, 1, { &value.size } };
		}
		return { rule, { value.type }, 1, { &value.destination, &value.size } };
	}

	lower_result lower( lift_context& context, const bulk_reduce& operation )
	{
		const auto& entry
		    = entries_of( operation.route )[ reduce_entry_index( operation ) ];
		if ( operation.no_flush && !entry.no_flush )
		{
			return lift_context::failure(
			    operation.no_flush_span, "unsupported modifier '.noftz'" );
		}
		if ( operation.route == bulk_route::cluster_from_cta
		    && ( operation.scope == atomic_scope::gpu
		        || operation.scope == atomic_scope::system ) )
		{
			return lift_context::failure( operation.destination.span,
			    "a .shared::cluster reduction supports only the .cta and .cluster "
			    "scopes" );
		}
		if ( auto checked = check_size( operation.size ); !checked )
		{
			return std::unexpected( checked.error() );
		}
		const bool to_global = operation.route == bulk_route::global_from_cta;
		const auto destination = read_memory_address( context, operation.destination,
		    to_global ? memory_space::global : memory_space::shared );
		if ( !destination )
		{
			return std::unexpected( destination.error() );
		}
		const auto source
		    = read_memory_address( context, operation.source, memory_space::shared );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		const auto barrier = read_barrier( context, operation.barrier );
		const auto policy = read_optional( context, operation.policy, b64 );
		if ( !barrier || !policy )
		{
			return std::unexpected( !barrier ? barrier.error() : policy.error() );
		}
		ir::bulk_reduce result{ lower_route( operation.route ), std::nullopt,
		    static_cast<ir::bulk_reduction>( operation.operation ),
		    lower_element( operation.type ), operation.no_flush, *destination, *source,
		    context.read_operand( operation.size, 32 ), *barrier, *policy };
		if ( operation.scope != atomic_scope::unspecified )
		{
			result.scope = lower_scope( operation.scope );
		}
		return result;
	}

	instruction_view describe( const bulk_prefetch& value )
	{
		const auto hint = value.policy ? 1 : value.evict_last ? 2 : 0;
		return {
		    rule_at( table().prefetch + hint ), {}, 0, { &value.source, &value.size } };
	}

	lower_result lower( lift_context& context, const bulk_prefetch& operation )
	{
		if ( auto checked = check_size( operation.size ); !checked )
		{
			return std::unexpected( checked.error() );
		}
		const auto source
		    = read_memory_address( context, operation.source, memory_space::global );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		const auto policy = read_optional( context, operation.policy, b64 );
		if ( !policy )
		{
			return std::unexpected( policy.error() );
		}
		return ir::bulk_prefetch{ *source, context.read_operand( operation.size, 32 ),
		    *policy, operation.evict_last };
	}

	instruction_view describe( const bulk_commit& )
	{
		return { rule_at( table().commit ), {}, 0, {} };
	}

	lower_result lower( lift_context&, const bulk_commit& )
	{
		return ir::bulk_commit{};
	}

	instruction_view describe( const bulk_wait& value )
	{
		return { rule_at( table().wait[ value.read ? 1
		                 : value.async_proxy_only  ? 2
		                                           : 0 ] ),
		    {}, 0, {} };
	}

	// cuda::ptx spells the count as a template argument of type int.
	lower_result lower( lift_context&, const bulk_wait& operation )
	{
		const auto pending = integer_literal( operation.pending );
		if ( !pending || *pending > 0x7fffffffu )
		{
			return lift_context::failure( operation.pending.span,
			    "cp.async.bulk.wait_group requires an integer constant below 2^31" );
		}
		return ir::bulk_wait{ operation.read, operation.async_proxy_only,
		    static_cast<std::uint32_t>( *pending ) };
	}

	instruction_view describe( const proxy_fence& value )
	{
		switch ( value.space )
		{
		case memory_space::global:
			return { rule_at( table().fence[ 1 ] ), {}, 0, {} };
		case memory_space::shared:
			return { rule_at( table().fence[ value.cluster ? 3 : 2 ] ), {}, 0, {} };
		default:
			return { rule_at( table().fence[ 0 ] ), {}, 0, {} };
		}
	}

	lower_result lower( lift_context&, const proxy_fence& operation )
	{
		return ir::proxy_fence{ lower_space( operation.space ), operation.cluster };
	}

	instruction_view describe( const tensormap_fence& value )
	{
		const auto scope = static_cast<std::size_t>( value.scope ) - 1;
		if ( value.acquire )
		{
			return { rule_at( table().tensormap_fence[ 4 + scope ] ), {}, 0,
			    { &*value.tensor_map } };
		}
		return { rule_at( table().tensormap_fence[ scope ] ), {}, 0, {} };
	}

	// PTX ISA 9.7.15.4: the acquire fence covers the 128-byte tensor map at the address.
	lower_result lower( lift_context& context, const tensormap_fence& operation )
	{
		ir::tensormap_fence result{
		    operation.acquire, lower_scope( operation.scope ), std::nullopt };
		if ( !operation.acquire )
		{
			return result;
		}
		if ( integer_literal( *operation.size ) != 128 )
		{
			return lift_context::failure(
			    operation.size->span, "the tensor-map fence size must be 128" );
		}
		const auto address
		    = read_memory_address( context, *operation.tensor_map, memory_space::generic );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		result.address = *address;
		return result;
	}

	instruction_view describe( const bulk_store& value )
	{
		return { rule_at( table().store[ ( value.weak ? 2 : 0 )
		             + ( value.space == memory_space::shared ? 1 : 0 ) ] ),
		    {}, 0, { &value.address } };
	}

	// PTX ISA 9.7.10.14: initval must be 0 and size a multiple of 8 up to 16777216; a
	// 32-bit size needs PTX 9.0.
	lower_result lower( lift_context& context, const bulk_store& operation )
	{
		if ( integer_literal( operation.initial ) != 0 )
		{
			return lift_context::failure(
			    operation.initial.span, "st.bulk requires an initval of 0" );
		}
		unsigned bits = 64;
		if ( const auto* reg = std::get_if<register_id>( &operation.size.value ) )
		{
			bits = context.register_type( *reg ).bits;
			if ( bits == 32 && program_version( context ) < isa_version{ 9, 0 } )
			{
				return lift_context::failure(
				    operation.size.span, "a 32-bit st.bulk size requires PTX 9.0" );
			}
		}
		else if ( const auto literal = integer_literal( operation.size );
		    literal && ( *literal % 8 != 0 || *literal > 16777216 ) )
		{
			return lift_context::failure( operation.size.span,
			    "st.bulk size must be a multiple of 8 up to 16777216" );
		}
		const auto size = read_exact( context, operation.size,
		    { type_class::unsigned_integer,
		        static_cast<std::uint8_t>( bits == 32 ? 32 : 64 ) } );
		if ( !size )
		{
			return std::unexpected( size.error() );
		}
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		return ir::bulk_store{
		    operation.weak, lower_space( operation.space ), *address, *size };
	}

	instruction_view describe( const tensor_copy& value )
	{
		auto index = table().tensor[ tensor_key( tensor_route_index( value.route ),
		    value.dimensions - 1u, static_cast<std::size_t>( value.mode ),
		    static_cast<std::size_t>( value.report ),
		    static_cast<std::size_t>( value.multicast ), value.cta_group,
		    value.hinted ? 1 : 0 ) ];
		if ( index == missing )
		{
			index = table().tensor[ tensor_key( tensor_route_index( value.route ),
			    value.dimensions - 1u, 0, 0, 0, 0, 0 ) ];
		}
		return tensor_view( index, value.tensor, value.mode, value.multicast );
	}

	lower_result lower( lift_context& context, const tensor_copy& operation )
	{
		if ( !mode_fits(
		         static_cast<std::size_t>( operation.mode ), operation.dimensions ) )
		{
			return lift_context::failure( operation.tensor.span,
			    "the load mode does not support ."
			        + std::to_string( operation.dimensions ) + "d tensors" );
		}
		const auto shared
		    = read_memory_address( context, operation.shared, memory_space::shared );
		if ( !shared )
		{
			return std::unexpected( shared.error() );
		}
		const auto tensor = lower_tensor( context, operation.tensor, operation.dimensions,
		    operation.mode, operation.multicast );
		const auto offsets = lower_offsets( context, operation.im2col );
		const auto barrier = read_barrier( context, operation.barrier );
		if ( !tensor || !offsets || !barrier )
		{
			return std::unexpected( !tensor
			        ? tensor.error()
			        : ( !offsets ? offsets.error() : barrier.error() ) );
		}
		const auto mask = read_optional( context, operation.cta_mask,
		    operation.multicast == bulk_multicast::cluster_32b ? b32 : b16 );
		const auto policy = read_optional( context, operation.policy, b64 );
		if ( !mask || !policy )
		{
			return std::unexpected( !mask ? mask.error() : policy.error() );
		}
		return ir::tensor_copy{ lower_route( operation.route ),
		    static_cast<ir::tensor_mode>( operation.mode ),
		    static_cast<ir::bulk_report>( operation.report ),
		    static_cast<ir::bulk_multicast>( operation.multicast ), operation.cta_group,
		    *shared, *tensor, *barrier, *offsets, *mask, *policy };
	}

	instruction_view describe( const tensor_reduce& value )
	{
		auto mode = mode_index( reduce_modes, value.mode );
		if ( !mode_fits( static_cast<std::size_t>( value.mode ), value.dimensions ) )
		{
			mode = 0;
		}
		const auto key
		    = ( ( static_cast<std::size_t>( value.operation ) * 5 + value.dimensions - 1 )
		              * 4
		          + mode )
		        * 2
		    + ( value.hinted ? 1 : 0 );
		return tensor_view( table().tensor_reduce[ key ], value.tensor, value.mode );
	}

	lower_result lower( lift_context& context, const tensor_reduce& operation )
	{
		if ( !mode_fits(
		         static_cast<std::size_t>( operation.mode ), operation.dimensions ) )
		{
			return lift_context::failure(
			    operation.tensor.span, "the im2col modes need 3D to 5D tensors" );
		}
		const auto source
		    = read_memory_address( context, operation.source, memory_space::shared );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		const auto tensor = lower_tensor(
		    context, operation.tensor, operation.dimensions, operation.mode );
		const auto policy = read_optional( context, operation.policy, b64 );
		if ( !tensor || !policy )
		{
			return std::unexpected( !tensor ? tensor.error() : policy.error() );
		}
		return ir::tensor_reduce{ static_cast<ir::bulk_reduction>( operation.operation ),
		    static_cast<ir::tensor_mode>( operation.mode ), *source, *tensor, *policy };
	}

	instruction_view describe( const tensor_prefetch& value )
	{
		auto mode = mode_index( prefetch_modes, value.mode );
		if ( !mode_fits( static_cast<std::size_t>( value.mode ), value.dimensions ) )
		{
			mode = 0;
		}
		const std::size_t hint = value.policy ? 1 : value.evict_last ? 2 : 0;
		const auto key = ( ( value.dimensions - 1u ) * 6 + mode ) * 3 + hint;
		return tensor_view( table().tensor_prefetch[ key ], value.tensor, value.mode );
	}

	lower_result lower( lift_context& context, const tensor_prefetch& operation )
	{
		if ( !mode_fits(
		         static_cast<std::size_t>( operation.mode ), operation.dimensions ) )
		{
			return lift_context::failure( operation.tensor.span,
			    "the load mode does not support ."
			        + std::to_string( operation.dimensions ) + "d tensors" );
		}
		const auto tensor = lower_tensor(
		    context, operation.tensor, operation.dimensions, operation.mode );
		const auto offsets = lower_offsets( context, operation.im2col );
		const auto policy = read_optional( context, operation.policy, b64 );
		if ( !tensor || !offsets || !policy )
		{
			return std::unexpected( !tensor
			        ? tensor.error()
			        : ( !offsets ? offsets.error() : policy.error() ) );
		}
		return ir::tensor_prefetch{ static_cast<ir::tensor_mode>( operation.mode ),
		    operation.evict_last, *tensor, *offsets, *policy };
	}

	instruction_view describe( const tensormap_copy& value )
	{
		return {
		    rule_at(
		        table().tensormap_copy[ static_cast<std::size_t>( value.scope ) - 1 ] ),
		    {}, 0, { &value.destination } };
	}

	// PTX ISA 9.7.15.17: the only valid size is 128.
	lower_result lower( lift_context& context, const tensormap_copy& operation )
	{
		if ( integer_literal( operation.size ) != 128 )
		{
			return lift_context::failure(
			    operation.size.span, "tensormap.cp_fenceproxy requires a size of 128" );
		}
		const auto destination
		    = read_memory_address( context, operation.destination, memory_space::global );
		if ( !destination )
		{
			return std::unexpected( destination.error() );
		}
		const auto source
		    = read_memory_address( context, operation.source, memory_space::shared );
		if ( !source )
		{
			return std::unexpected( source.error() );
		}
		return ir::tensormap_copy{ lower_scope( operation.scope ), *destination, *source };
	}

	namespace
	{
		std::size_t space_index( memory_space space )
		{
			return space == memory_space::global ? 1
			    : space == memory_space::shared  ? 2
			                                     : 0;
		}

		// Table 36: the immediate values each .field3 field accepts.
		std::uint64_t field_limit( tensormap_field field )
		{
			switch ( field )
			{
			case tensormap_field::elemtype:
				return 15;
			case tensormap_field::interleave_layout:
				return 2;
			case tensormap_field::swizzle_mode:
				return 4;
			case tensormap_field::swizzle_atomicity:
				return 3;
			default:
				return 1;
			}
		}

		bool immediate_field( tensormap_field field )
		{
			return field == tensormap_field::elemtype
			    || field == tensormap_field::interleave_layout
			    || field == tensormap_field::swizzle_mode
			    || field == tensormap_field::swizzle_atomicity
			    || field == tensormap_field::fill_mode;
		}
	}

	instruction_view describe( const tensormap_replace& value )
	{
		const auto* rule
		    = rule_at( table().replace[ ( static_cast<std::size_t>( value.field ) * 4
		                                    + static_cast<std::size_t>( value.allocation ) )
		            * 3
		        + space_index( value.space ) ] );
		const unsigned count = value.field == tensormap_field::alloc_class ? 0 : 1;
		if ( value.space == memory_space::shared )
		{
			return { rule, { value.type }, count, {} };
		}
		return { rule, { value.type }, count, { &value.address } };
	}

	// PTX ISA 9.7.10.29: elemtype 13-15 and swizzle_mode 4 have additional target gates.
	lower_result lower( lift_context& context, const tensormap_replace& operation )
	{
		ir::tensormap_replace result{ static_cast<ir::tensormap_field>( operation.field ),
		    static_cast<ir::tensormap_allocation>( operation.allocation ),
		    lower_space( operation.space ), {}, 0, std::nullopt };
		if ( operation.ordinal )
		{
			const auto ordinal = integer_literal( *operation.ordinal );
			if ( !ordinal || *ordinal > 4 )
			{
				return lift_context::failure( operation.ordinal->span,
				    "the tensor-map field ordinal must be an integer in [0, 4]" );
			}
			result.ordinal = static_cast<std::uint8_t>( *ordinal );
		}
		if ( operation.value )
		{
			if ( immediate_field( operation.field ) )
			{
				const auto value = integer_literal( *operation.value );
				if ( !value || *value > field_limit( operation.field ) )
				{
					return lift_context::failure( operation.value->span,
					    "the tensor-map field value must be an integer "
					    "constant in [0, "
					        + std::to_string( field_limit( operation.field ) )
					        + "]" );
				}
				if ( operation.field == tensormap_field::elemtype && *value >= 13
				    && ( program_version( context ) < isa_version{ 8, 7 }
				        || !program_targets( context, atomicity_targets ) ) )
				{
					return lift_context::failure( operation.value->span,
					    "elemtype values 13 to 15 require PTX 8.7 and target "
					    "sm_100a/sm_101a/sm_120a or an sm_100f/sm_110f/sm_120f "
					    "family" );
				}
				if ( operation.field == tensormap_field::swizzle_mode && *value == 4
				    && ( program_version( context ) < isa_version{ 8, 8 }
				        || !program_targets( context, swizzle_96_targets ) ) )
				{
					return lift_context::failure( operation.value->span,
					    "swizzle_mode 4 requires PTX 8.8 and target sm_103a or "
					    "sm_107a" );
				}
				result.value = context.constant( 32, *value );
			}
			else
			{
				const auto value
				    = read_exact( context, *operation.value, operation.type );
				if ( !value )
				{
					return std::unexpected( value.error() );
				}
				result.value = *value;
			}
		}
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		result.address = *address;
		return result;
	}

	// ptxas requires a 64-bit query address even for .shared::cta.
	instruction_view describe( const tensormap_query& value )
	{
		const auto index = value.space == memory_space::param
		    ? ( value.explicit_entry ? 5u : 4u )
		    : value.space == memory_space::constant ? 3u
		                                            : space_index( value.space );
		const auto* rule = rule_at( table().query[ index ] );
		return { rule, {}, 0, { &value.address } };
	}

	lower_result lower( lift_context& context, const tensormap_query& operation )
	{
		if ( auto checked
		    = context.check_register( operation.destination, exact, predicate_type );
		    !checked )
		{
			return std::unexpected( checked.error() );
		}
		const auto address = operation.space == memory_space::param
		    ? context.read_tensor_map_parameter( operation.address )
		    : read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		const auto large = context.append( ir::width::b1,
		    ir::tensormap_query{ lower_space( operation.space ), *address } );
		return lift_context::assign( operation.destination.id, large );
	}
}
