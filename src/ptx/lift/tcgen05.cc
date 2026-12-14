// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100a, sm_101a/sm_110a, sm_103a, sm_107a or their sm_100f/sm_103f/sm_107f/sm_110f families).
#include "../target.hh"
#include "families.hh"
#include "memory.hh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		// PTX ISA 9.7.18 target notes. Most instructions: sm_100a, sm_101a (renamed
		// sm_110a), and from PTX 8.8 the sm_100f/sm_101f/sm_110f families.
		constexpr std::string_view base_targets[]{
		    "sm_100a", "sm_101a", "sm_110a", "sm_100f", "sm_101f", "sm_110f" };
		// tcgen05.shift, and tcgen05.mma.sp with .kind::mxf4/.kind::mxf4nvf4.
		constexpr std::string_view architecture_targets[]{
		    "sm_100a", "sm_101a", "sm_103a", "sm_107a", "sm_110a" };
		// .exclusive and .block16/.block32.
		constexpr std::string_view family_targets[]{ "sm_100f", "sm_110f" };
		// .kind::i8.
		constexpr std::string_view integer_targets[]{ "sm_100a", "sm_101a", "sm_110a" };
		// .scale_vec::NX.
		constexpr std::string_view vector_scale_targets[]{ "sm_100a" };
		// tcgen05.mma.sp .kind::mxf4/.kind::mxf4nvf4 with .block16/.block32.
		constexpr std::string_view sparse_block_targets[]{
		    "sm_100a", "sm_103a", "sm_107a", "sm_110a" };
		constexpr std::string_view scale_input_targets[]{ "sm_100a", "sm_100f" };
		// tcgen05.ld.red: sm_101a (renamed sm_110a) and the sm_101f/sm_103f/sm_110f families.
		constexpr std::string_view reduction_targets[]{
		    "sm_101a", "sm_110a", "sm_101f", "sm_103f", "sm_110f" };
		// .kind::ti16, .decompress::lut::b, .collector::b::*, tcgen05.commit
		// .multicast::cluster::32b and .sync_restrict::shared::read::mma::a (PTX 9.4).
		constexpr std::string_view sm107_family_targets[]{ "sm_107f" };
		// tcgen05.ld{.red}.spcompress, and the sm_107f qualifiers combined with forms that
		// require an architecture-specific target.
		constexpr std::string_view sm107_architecture_targets[]{ "sm_107a" };

		struct requirement
		{
			isa_version version{ 8, 6 };
			std::span<const std::string_view> targets{ base_targets };
		};

		std::string_view operation_spelling( tcgen05_operation operation )
		{
			constexpr std::string_view names[]{ "alloc", "dealloc",
			    "relinquish_alloc_permit", "ld", "st", "wait::ld", "wait::st", "cp",
			    "shift", "fence::before_thread_sync", "fence::after_thread_sync",
			    "commit", "mma" };
			return names[ static_cast<std::size_t>( operation ) ];
		}

		std::string_view shape_spelling( tcgen05_shape shape )
		{
			constexpr std::string_view names[]{ "", "16x64b", "16x128b", "16x256b",
			    "32x32b", "16x32bx2", "128x256b", "4x256b", "128x128b", "64x128b",
			    "32x128b" };
			return names[ static_cast<std::size_t>( shape ) ];
		}

		std::string_view multicast_spelling( tcgen05_multicast multicast )
		{
			constexpr std::string_view names[]{
			    "", "warpx2::02_13", "warpx2::01_23", "warpx4" };
			return names[ static_cast<std::size_t>( multicast ) ];
		}

		std::string_view source_format_spelling( tcgen05_source_format format )
		{
			constexpr std::string_view names[]{ "", "b6x16_p32", "b4x16_p64" };
			return names[ static_cast<std::size_t>( format ) ];
		}

		std::string_view kind_spelling( tcgen05_kind kind )
		{
			constexpr std::string_view names[]{ "", "kind::f16", "kind::tf32",
			    "kind::f8f6f4", "kind::i8", "kind::mxf8f6f4", "kind::mxf4",
			    "kind::mxf4nvf4", "kind::ti16" };
			return names[ static_cast<std::size_t>( kind ) ];
		}

		std::string_view scale_spelling( tcgen05_scale scale )
		{
			constexpr std::string_view names[]{ "", "scale_vec::1X", "scale_vec::2X",
			    "scale_vec::4X", "block16", "block32" };
			return names[ static_cast<std::size_t>( scale ) ];
		}

		std::string_view collector_spelling( tcgen05_collector usage )
		{
			constexpr std::string_view names[]{
			    "", "fill", "use", "lastuse", "discard" };
			return names[ static_cast<std::size_t>( usage ) ];
		}

		void append( std::string& result, std::string_view part )
		{
			if ( !part.empty() )
			{
				result += '.';
				result += part;
			}
		}

		std::string_view reduction_spelling( tcgen05_reduction reduction )
		{
			constexpr std::string_view names[]{ "", "min", "max" };
			return names[ static_cast<std::size_t>( reduction ) ];
		}

		std::string_view element_spelling( tcgen05_element element )
		{
			constexpr std::string_view names[]{ "", "u32", "s32", "f32" };
			return names[ static_cast<std::size_t>( element ) ];
		}

		std::string_view cta_mask_spelling( tcgen05_cta_mask mask )
		{
			constexpr std::string_view names[]{ "", "multicast::cluster",
			    "multicast::cluster::16b", "multicast::cluster::32b" };
			return names[ static_cast<std::size_t>( mask ) ];
		}

		// For ld.red, follow ISA examples and libcu++: .type.redOp{.abs}{.NaN}.
		// ld.spcompress instead puts .f32.b2 after .rowop.sp::2:4{.abs}{.NaN}.
		std::string spelling( const tcgen05_qualifiers& value )
		{
			std::string result = "tcgen05";
			append( result, operation_spelling( value.operation ) );
			append( result, value.reduce ? "red" : "" );
			append( result, value.sparse_compress ? "spcompress" : "" );
			append( result, value.weight_stationary ? "ws" : "" );
			append( result, value.sparse ? "sp" : "" );
			append( result, value.exclusive ? "exclusive" : "" );
			if ( value.cta_group != 0 )
			{
				result += ".cta_group::";
				result += static_cast<char>( '0' + value.cta_group );
			}
			append( result, value.sync ? "sync" : "" );
			append( result, value.aligned ? "aligned" : "" );
			append( result, kind_spelling( value.kind ) );
			append( result, value.block_scale ? "block_scale" : "" );
			append( result, value.decompress ? "decompress::lut::b" : "" );
			append( result, scale_spelling( value.scale ) );
			append( result, value.ashift ? "ashift" : "" );
			if ( value.collector_a != tcgen05_collector::none )
			{
				result += ".collector::a::";
				result += collector_spelling( value.collector_a );
			}
			if ( value.collector_b != tcgen05_collector::none )
			{
				result += ".collector::b";
				if ( value.collector_b_numbered )
				{
					result += static_cast<char>( '0' + value.collector_buffer );
				}
				result += "::";
				result += collector_spelling( value.collector_b );
			}
			append( result, value.arrive_one ? "mbarrier::arrive::one" : "" );
			append( result,
			    value.sync_restrict ? "sync_restrict::shared::read::mma::a" : "" );
			append( result,
			    value.space == tcgen05_space::shared_cta           ? "shared::cta"
			        : value.space == tcgen05_space::shared_cluster ? "shared::cluster"
			                                                       : "" );
			append( result, cta_mask_spelling( value.cta_mask ) );
			append( result, shape_spelling( value.shape ) );
			if ( value.repeat != 0 )
			{
				result += ".x";
				result += std::to_string( value.repeat );
			}
			if ( value.sparse_compress )
			{
				append( result, reduction_spelling( value.reduction ) );
				append( result, value.sparsity_2_4 ? "sp::2:4" : "" );
				append( result, value.absolute ? "abs" : "" );
				append( result, value.nan ? "NaN" : "" );
				append( result, element_spelling( value.element ) );
				append( result, value.index_b2 ? "b2" : "" );
			}
			else
			{
				append( result, element_spelling( value.element ) );
				append( result, reduction_spelling( value.reduction ) );
				append( result, value.absolute ? "abs" : "" );
				append( result, value.nan ? "NaN" : "" );
				append( result, value.sparsity_2_4 ? "sp::2:4" : "" );
				append( result, value.index_b2 ? "b2" : "" );
			}
			append( result,
			    !value.packed                                    ? ""
			        : value.operation == tcgen05_operation::load ? "pack::16b"
			                                                     : "unpack::16b" );
			append( result, multicast_spelling( value.multicast ) );
			append( result, value.destination_format ? "b8x16" : "" );
			append( result, source_format_spelling( value.source_format ) );
			append( result, value.down ? "down" : "" );
			append( result, value.b32 ? "b32" : "" );
			append( result, value.b64 ? "b64" : "" );
			return result;
		}

		// Registers per thread of a tcgen05.ld/st shape and .num (Table 59); 0 if invalid.
		unsigned register_count( tcgen05_shape shape, unsigned repeat )
		{
			switch ( shape )
			{
			case tcgen05_shape::s16x64b:
			case tcgen05_shape::s32x32b:
			case tcgen05_shape::s16x32bx2:
				return repeat;
			case tcgen05_shape::s16x128b:
				return repeat <= 64 ? repeat * 2 : 0;
			case tcgen05_shape::s16x256b:
				return repeat <= 32 ? repeat * 4 : 0;
			default:
				return 0;
			}
		}

		bool is_block_scaled( tcgen05_kind kind )
		{
			return kind == tcgen05_kind::mxf8f6f4 || kind == tcgen05_kind::mxf4
			    || kind == tcgen05_kind::mxf4nvf4;
		}

		bool is_fp4( tcgen05_kind kind )
		{
			return kind == tcgen05_kind::mxf4 || kind == tcgen05_kind::mxf4nvf4;
		}

		class catalog
		{
		public:
			catalog()
			{
				add_memory_management();
				add_data_movement();
				add_synchronization();
				add_mma();
				rules_.reserve( names_.size() );
				for ( std::size_t index = 0; index < names_.size(); ++index )
				{
					index_.emplace( names_[ index ], index );
					rules_.push_back( { names_[ index ], {}, {},
					    requirements_[ index ].version, 100,
					    requirements_[ index ].targets, true } );
				}
			}

			[[nodiscard]] std::span<const instruction_rule> rules() const noexcept
			{
				return rules_;
			}

			[[nodiscard]] const instruction_rule* find( const std::string& name ) const
			{
				const auto found = index_.find( name );
				return found == index_.end() ? nullptr : &rules_[ found->second ];
			}

		private:
			void add( const tcgen05_qualifiers& value, requirement required = {} )
			{
				names_.push_back( spelling( value ) );
				requirements_.push_back( required );
			}

			static tcgen05_qualifiers base( tcgen05_operation operation )
			{
				tcgen05_qualifiers value{};
				value.operation = operation;
				return value;
			}

			void add_memory_management()
			{
				for ( const std::uint8_t group : { 1, 2 } )
				{
					for ( const bool exclusive : { false, true } )
					{
						const requirement required = exclusive
						    ? requirement{ { 9, 4 }, family_targets }
						    : requirement{};
						auto value = base( tcgen05_operation::alloc );
						value.cta_group = group;
						value.exclusive = exclusive;
						value.sync = true;
						value.aligned = true;
						value.b32 = true;
						for ( const auto space : { tcgen05_space::generic,
						          tcgen05_space::shared_cta } )
						{
							value.space = space;
							add( value, required );
						}
						value.operation = tcgen05_operation::dealloc;
						value.space = tcgen05_space::generic;
						add( value, required );
					}
					auto value
					    = base( tcgen05_operation::relinquish_alloc_permit );
					value.cta_group = group;
					value.sync = true;
					value.aligned = true;
					add( value );
				}
			}

			void add_data_movement()
			{
				for ( const auto operation :
				    { tcgen05_operation::load, tcgen05_operation::store } )
				{
					for ( const auto shape :
					    { tcgen05_shape::s16x64b, tcgen05_shape::s16x128b,
					        tcgen05_shape::s16x256b, tcgen05_shape::s32x32b,
					        tcgen05_shape::s16x32bx2 } )
					{
						for ( unsigned repeat = 1; repeat <= 128;
						    repeat *= 2 )
						{
							if ( register_count( shape, repeat ) == 0 )
							{
								continue;
							}
							for ( const bool packed : { false, true } )
							{
								auto value = base( operation );
								value.sync = true;
								value.aligned = true;
								value.shape = shape;
								value.repeat
								    = static_cast<std::uint8_t>(
								        repeat );
								value.packed = packed;
								value.b32 = true;
								add( value );
							}
						}
					}
				}
				constexpr std::pair<tcgen05_shape, tcgen05_multicast> copies[]{
				    { tcgen05_shape::s128x256b, tcgen05_multicast::none },
				    { tcgen05_shape::s4x256b, tcgen05_multicast::none },
				    { tcgen05_shape::s128x128b, tcgen05_multicast::none },
				    { tcgen05_shape::s64x128b, tcgen05_multicast::warpx2_02_13 },
				    { tcgen05_shape::s64x128b, tcgen05_multicast::warpx2_01_23 },
				    { tcgen05_shape::s32x128b, tcgen05_multicast::warpx4 } };
				for ( const std::uint8_t group : { 1, 2 } )
				{
					for ( const auto [ shape, multicast ] : copies )
					{
						for ( const auto format :
						    { tcgen05_source_format::none,
						        tcgen05_source_format::b6x16_p32,
						        tcgen05_source_format::b4x16_p64 } )
						{
							auto value
							    = base( tcgen05_operation::copy );
							value.cta_group = group;
							value.shape = shape;
							value.multicast = multicast;
							value.destination_format
							    = format != tcgen05_source_format::none;
							value.source_format = format;
							add( value );
						}
					}
					auto value = base( tcgen05_operation::shift );
					value.cta_group = group;
					value.down = true;
					add( value, { { 8, 6 }, architecture_targets } );
				}
				add_reduction_loads();
			}

			// tcgen05.ld.red (PTX 8.8) and tcgen05.ld{.red}.spcompress (PTX 9.4, sm_107a).
			void add_reduction_loads()
			{
				constexpr tcgen05_reduction reductions[]{
				    tcgen05_reduction::min, tcgen05_reduction::max };
				for ( const auto shape :
				    { tcgen05_shape::s32x32b, tcgen05_shape::s16x32bx2 } )
				{
					for ( unsigned repeat = 2; repeat <= 128; repeat *= 2 )
					{
						for ( const auto element :
						    { tcgen05_element::u32, tcgen05_element::s32,
						        tcgen05_element::f32 } )
						{
							for ( const auto reduction : reductions )
							{
								for ( const bool absolute :
								    { false, true } )
								{
									for ( const bool nan :
									    { false, true } )
									{
										if ( element
										        != tcgen05_element::
										            f32
										    && ( absolute
										        || nan ) )
										{
											continue;
										}
										auto value = base(
										    tcgen05_operation::
										        load );
										value.reduce = true;
										value.sync = true;
										value.aligned
										    = true;
										value.shape = shape;
										value.repeat
										    = static_cast<
										        std::
										            uint8_t>(
										        repeat );
										value.element
										    = element;
										value.reduction
										    = reduction;
										value.absolute
										    = absolute;
										value.nan = nan;
										add( value,
										    { { 8, 8 },
										        reduction_targets } );
									}
								}
							}
						}
					}
				}
				for ( const bool reduce : { false, true } )
				{
					for ( unsigned repeat = 4; repeat <= 128; repeat *= 2 )
					{
						for ( const auto reduction : reductions )
						{
							for ( const bool absolute :
							    { false, true } )
							{
								// .NaN applies to the reduction only.
								for ( const bool nan :
								    { false, true } )
								{
									if ( nan && !reduce )
									{
										continue;
									}
									auto value = base(
									    tcgen05_operation::
									        load );
									value.reduce = reduce;
									value.sparse_compress
									    = true;
									value.sync = true;
									value.aligned = true;
									value.shape
									    = tcgen05_shape::
									        s32x32b;
									value.repeat = static_cast<
									    std::uint8_t>( repeat );
									value.reduction = reduction;
									value.sparsity_2_4 = true;
									value.absolute = absolute;
									value.nan = nan;
									value.element
									    = tcgen05_element::f32;
									value.index_b2 = true;
									add( value,
									    { { 9, 4 },
									        sm107_architecture_targets } );
								}
							}
						}
					}
				}
			}

			void add_synchronization()
			{
				for ( const auto operation : { tcgen05_operation::wait_load,
				          tcgen05_operation::wait_store } )
				{
					auto value = base( operation );
					value.sync = true;
					value.aligned = true;
					add( value );
				}
				add( base( tcgen05_operation::fence_before ) );
				add( base( tcgen05_operation::fence_after ) );
				for ( const std::uint8_t group : { 1, 2 } )
				{
					for ( const auto space : { tcgen05_space::generic,
					          tcgen05_space::shared_cluster } )
					{
						for ( const auto mask : { tcgen05_cta_mask::none,
						          tcgen05_cta_mask::cluster,
						          tcgen05_cta_mask::cluster_16b,
						          tcgen05_cta_mask::cluster_32b } )
						{
							for ( const bool restricted :
							    { false, true } )
							{
								auto value = base(
								    tcgen05_operation::commit );
								value.cta_group = group;
								value.arrive_one = true;
								value.sync_restrict = restricted;
								value.space = space;
								value.cta_mask = mask;
								value.b64 = true;
								if ( restricted
								    || mask
								        == tcgen05_cta_mask::
								            cluster_32b )
								{
									add( value,
									    { { 9, 4 },
									        sm107_family_targets } );
									continue;
								}
								add( value,
								    { mask
								                == tcgen05_cta_mask::
								                    cluster_16b
								            ? isa_version{ 9, 4 }
								            : isa_version{ 8, 6 },
								        base_targets } );
							}
						}
					}
				}
			}

			// sm_107f qualifiers exclude sm_100a-only scale vectors and .kind::i8.
			static std::optional<requirement> mma_requirement(
			    const tcgen05_qualifiers& value )
			{
				requirement result{};
				if ( value.kind == tcgen05_kind::mxf4nvf4 )
				{
					result.version = { 8, 7 };
				}
				const bool block_size = value.scale == tcgen05_scale::block16
				    || value.scale == tcgen05_scale::block32;
				if ( block_size )
				{
					result.version = { 8, 8 };
				}
				const bool vector_scale
				    = value.scale != tcgen05_scale::none && !block_size;
				if ( value.kind == tcgen05_kind::i8 )
				{
					result.targets = integer_targets;
				}
				else if ( vector_scale )
				{
					result.targets = vector_scale_targets;
				}
				else if ( value.sparse && is_fp4( value.kind ) )
				{
					result.targets = block_size
					    ? std::span<const std::string_view>(
					          sparse_block_targets )
					    : std::span<const std::string_view>(
					          architecture_targets );
				}
				else if ( block_size )
				{
					result.targets = family_targets;
				}
				const bool sm107 = value.kind == tcgen05_kind::ti16
				    || value.decompress
				    || ( value.collector_b != tcgen05_collector::none
				        && !value.weight_stationary );
				if ( !sm107 )
				{
					return result;
				}
				result.version = std::max( result.version, isa_version{ 9, 4 } );
				if ( provides_target_features( "sm_107f", result.targets ) )
				{
					result.targets = sm107_family_targets;
					return result;
				}
				if ( provides_target_features( "sm_107a", result.targets ) )
				{
					result.targets = sm107_architecture_targets;
					return result;
				}
				return std::nullopt;
			}

			void add_mma( const tcgen05_qualifiers& value )
			{
				if ( const auto required = mma_requirement( value ) )
				{
					add( value, *required );
				}
			}

			// The ISA syntax forms of `.collector::b::*` outside tcgen05.mma.ws: never with
			// .kind::i8, always with .kind::ti16, and otherwise after a collector_a usage or
			// .ashift (block-scaled kinds: after a collector_a usage).
			static bool collector_b_allowed( const tcgen05_qualifiers& value )
			{
				if ( value.kind == tcgen05_kind::i8 )
				{
					return value.collector_b == tcgen05_collector::none;
				}
				if ( value.kind == tcgen05_kind::ti16 )
				{
					return value.collector_b != tcgen05_collector::none;
				}
				return value.collector_b == tcgen05_collector::none
				    || value.collector_a != tcgen05_collector::none
				    || ( value.ashift && !value.block_scale );
			}

			void add_mma()
			{
				constexpr tcgen05_collector usages[]{ tcgen05_collector::fill,
				    tcgen05_collector::use, tcgen05_collector::last_use,
				    tcgen05_collector::discard };
				constexpr tcgen05_collector optional_usages[]{
				    tcgen05_collector::none, tcgen05_collector::fill,
				    tcgen05_collector::use, tcgen05_collector::last_use,
				    tcgen05_collector::discard };
				constexpr tcgen05_kind plain_kinds[]{ tcgen05_kind::f16,
				    tcgen05_kind::tf32, tcgen05_kind::f8f6f4, tcgen05_kind::i8,
				    tcgen05_kind::ti16 };
				for ( const bool sparse : { false, true } )
				{
					auto value = base( tcgen05_operation::mma );
					value.sparse = sparse;
					value.weight_stationary = true;
					value.cta_group = 1;
					for ( const auto kind : plain_kinds )
					{
						value.kind = kind;
						value.collector_b = tcgen05_collector::none;
						value.collector_b_numbered = false;
						value.collector_buffer = 0;
						add_mma( value );
						value.collector_b_numbered = true;
						for ( std::uint8_t buffer = 0; buffer < 4;
						    ++buffer )
						{
							for ( const auto usage : usages )
							{
								value.collector_b = usage;
								value.collector_buffer = buffer;
								add_mma( value );
							}
						}
					}
					value.weight_stationary = false;
					value.collector_b_numbered = false;
					value.collector_buffer = 0;
					for ( const std::uint8_t group : { 1, 2 } )
					{
						value.cta_group = group;
						value.block_scale = false;
						value.scale = tcgen05_scale::none;
						for ( const auto kind : plain_kinds )
						{
							value.kind = kind;
							for ( const bool ashift : { false, true } )
							{
								value.ashift = ashift;
								for ( const auto usage_a :
								    optional_usages )
								{
									if ( ashift
									    && ( usage_a
									            == tcgen05_collector::
									                fill
									        || usage_a
									            == tcgen05_collector::
									                use ) )
									{
										continue;
									}
									value.collector_a = usage_a;
									for ( const auto usage_b :
									    optional_usages )
									{
										value.collector_b
										    = usage_b;
										if (
										    collector_b_allowed(
										        value ) )
										{
											add_mma(
											    value );
										}
									}
								}
							}
						}
						value.ashift = false;
						value.block_scale = true;
						constexpr std::pair<tcgen05_kind, tcgen05_scale>
						    scaled[]{ { tcgen05_kind::mxf8f6f4,
						                  tcgen05_scale::none },
						        { tcgen05_kind::mxf8f6f4,
						            tcgen05_scale::vector_1x },
						        { tcgen05_kind::mxf8f6f4,
						            tcgen05_scale::block32 },
						        { tcgen05_kind::mxf4, tcgen05_scale::none },
						        { tcgen05_kind::mxf4,
						            tcgen05_scale::vector_2x },
						        { tcgen05_kind::mxf4,
						            tcgen05_scale::block32 },
						        { tcgen05_kind::mxf4nvf4,
						            tcgen05_scale::vector_2x },
						        { tcgen05_kind::mxf4nvf4,
						            tcgen05_scale::vector_4x },
						        { tcgen05_kind::mxf4nvf4,
						            tcgen05_scale::block16 },
						        { tcgen05_kind::mxf4nvf4,
						            tcgen05_scale::block32 } };
						for ( const auto [ kind, scale ] : scaled )
						{
							value.kind = kind;
							value.scale = scale;
							for ( const auto usage_a : optional_usages )
							{
								value.collector_a = usage_a;
								for ( const auto usage_b :
								    optional_usages )
								{
									value.collector_b = usage_b;
									if ( collector_b_allowed(
									         value ) )
									{
										add_mma( value );
									}
								}
							}
						}
						if ( sparse )
						{
							continue;
						}
						// .decompress::lut::b: dense .kind::f8f6f4, or .kind::mxf8f6f4 with
						// .block_scale{.block32}, each with optional collector usages.
						constexpr std::tuple<tcgen05_kind, bool,
						    tcgen05_scale>
						    decompressed[]{ { tcgen05_kind::f8f6f4, false,
						                        tcgen05_scale::none },
						        { tcgen05_kind::mxf8f6f4, true,
						            tcgen05_scale::none },
						        { tcgen05_kind::mxf8f6f4, true,
						            tcgen05_scale::block32 } };
						value.decompress = true;
						for ( const auto [ kind, block_scale, scale ] :
						    decompressed )
						{
							value.kind = kind;
							value.block_scale = block_scale;
							value.scale = scale;
							for ( const auto usage_a : optional_usages )
							{
								value.collector_a = usage_a;
								for ( const auto usage_b :
								    optional_usages )
								{
									value.collector_b = usage_b;
									add_mma( value );
								}
							}
						}
						value.decompress = false;
						value.collector_a = tcgen05_collector::none;
						value.collector_b = tcgen05_collector::none;
					}
				}
			}

			std::vector<std::string> names_;
			std::vector<requirement> requirements_;
			std::vector<instruction_rule> rules_;
			std::unordered_map<std::string_view, std::size_t> index_;
		};

		const catalog& tcgen05_catalog()
		{
			static const catalog value;
			return value;
		}

		constexpr instruction_rule unknown_rule{ "tcgen05 instruction", {}, {} };

		ir::tcgen05_qualifiers lower_qualifiers( const tcgen05_qualifiers& value )
		{
			ir::tcgen05_qualifiers result;
			result.operation = static_cast<ir::tcgen05_operation>( value.operation );
			result.cta_group = value.cta_group;
			result.exclusive = value.exclusive;
			result.space = static_cast<ir::tcgen05_space>( value.space );
			result.shape = static_cast<ir::tcgen05_shape>( value.shape );
			result.packed = value.packed;
			result.multicast = static_cast<ir::tcgen05_multicast>( value.multicast );
			result.source_format
			    = static_cast<ir::tcgen05_source_format>( value.source_format );
			result.sparse = value.sparse;
			result.weight_stationary = value.weight_stationary;
			result.kind = static_cast<ir::tcgen05_kind>( value.kind );
			result.scale = static_cast<ir::tcgen05_scale>( value.scale );
			result.ashift = value.ashift;
			result.collector_a
			    = static_cast<ir::tcgen05_collector>( value.collector_a );
			result.collector_b
			    = static_cast<ir::tcgen05_collector>( value.collector_b );
			result.collector_buffer = value.collector_buffer;
			result.decompress = value.decompress;
			result.reduce = value.reduce;
			result.sparse_compress = value.sparse_compress;
			result.reduction = static_cast<ir::tcgen05_reduction>( value.reduction );
			result.absolute = value.absolute;
			result.nan = value.nan;
			result.element = static_cast<ir::tcgen05_element>( value.element );
			return result;
		}

		class tcgen05_lowering
		{
		public:
			tcgen05_lowering( lift_context& context,
			    const tcgen05_instruction& operation, std::string name )
			    : context_( context )
			    , operation_( operation )
			    , name_( std::move( name ) )
			{
			}

			[[nodiscard]] bool next( tcgen05_item kind ) const
			{
				return item_ < operation_.layout.size()
				    && operation_.layout[ item_ ] == kind;
			}

			[[nodiscard]] bool done() const
			{
				return item_ == operation_.layout.size();
			}

			[[nodiscard]] std::unexpected<diagnostic> mismatch() const
			{
				return lift_context::failure( operation_.operands_span,
				    "operands do not match '" + name_ + "'" );
			}

			[[nodiscard]] std::unexpected<diagnostic> fail( std::string message ) const
			{
				return lift_context::failure(
				    operation_.operands_span, std::move( message ) );
			}

			// Tensor Memory address arithmetic wraps at 32 bits.
			check_result tensor_address()
			{
				if ( !next( tcgen05_item::address ) )
				{
					return mismatch();
				}
				const auto& address = take_address();
				const auto* base = std::get_if<register_id>( &address.base );
				if ( base == nullptr )
				{
					return lift_context::failure( address.base_span,
					    "a Tensor Memory address must be a 32-bit register" );
				}
				if ( auto checked
				    = context_.check_register( { *base, address.base_span },
				        operand_role::exact, { type_class::unsigned_integer, 32 } );
				    !checked )
				{
					return checked;
				}
				auto value = context_.read_register( *base );
				if ( address.offset != 0 )
				{
					const auto offset = context_.constant( 32,
					    static_cast<std::uint64_t>( address.offset )
					        & 0xffffffffu );
					value = context_.append(
					    ir::width::b32, ir::add{ value, offset } );
				}
				push(
				    ir::tcgen05_operand_kind::input, ir::width::b32, value.index );
				group( ir::tcgen05_group_kind::address, 1 );
				return {};
			}

			check_result memory_address( memory_space space )
			{
				if ( !next( tcgen05_item::address ) )
				{
					return mismatch();
				}
				const auto& address = take_address();
				if ( !window_space( space ) )
				{
					if ( auto checked = context_.check_operand( address,
					         operand_role::address,
					         { type_class::unsigned_integer, 64 } );
					    !checked )
					{
						return checked;
					}
				}
				const auto value = read_memory_address( context_, address, space );
				if ( !value )
				{
					return std::unexpected( value.error() );
				}
				push(
				    ir::tcgen05_operand_kind::input, ir::width::b64, value->index );
				group( ir::tcgen05_group_kind::address, 1 );
				return {};
			}

			check_result value( unsigned bits )
			{
				if ( !next( tcgen05_item::scalar ) )
				{
					return mismatch();
				}
				const auto& item = take_scalar();
				const scalar_type expected{ type_class::unsigned_integer,
				    static_cast<std::uint8_t>( bits ) };
				if ( const auto* literal = std::get_if<immediate>( &item.value ) )
				{
					if ( literal->kind != literal_kind::integer )
					{
						return lift_context::failure(
						    item.span, "expected an integer operand" );
					}
				}
				else if ( auto checked
				    = context_.check_operand( item, operand_role::exact, expected );
				    !checked )
				{
					return checked;
				}
				push( ir::tcgen05_operand_kind::input, width_of( bits ),
				    context_.read_operand( item, bits ).index );
				group( ir::tcgen05_group_kind::scalar, 1 );
				return {};
			}

			check_result constant( std::uint64_t maximum, std::string_view what )
			{
				if ( !next( tcgen05_item::scalar ) )
				{
					return mismatch();
				}
				const auto& item = take_scalar();
				const auto* literal = std::get_if<immediate>( &item.value );
				if ( literal == nullptr || literal->kind != literal_kind::integer
				    || literal->value > maximum )
				{
					return lift_context::failure( item.span,
					    "'" + name_ + "' requires " + std::string( what )
					        + " to be an integer constant in the range 0.."
					        + std::to_string( maximum ) );
				}
				push( ir::tcgen05_operand_kind::immediate, ir::width::b32,
				    literal->value );
				group( ir::tcgen05_group_kind::scalar, 1 );
				return {};
			}

			// enable-input-d: a predicate register or the literal 0 or 1.
			check_result predicate()
			{
				if ( !next( tcgen05_item::scalar ) )
				{
					return mismatch();
				}
				const auto& item = take_scalar();
				ir::expression_id result{};
				if ( const auto* literal = std::get_if<immediate>( &item.value ) )
				{
					if ( literal->kind != literal_kind::integer
					    || literal->value > 1 )
					{
						return lift_context::failure( item.span,
						    "expected a predicate or the constant 0 or 1" );
					}
					result = context_.constant( 1, literal->value );
				}
				else
				{
					if ( auto checked
					    = context_.check_operand( item, operand_role::exact,
					        { type_class::predicate, 1 } );
					    !checked )
					{
						return checked;
					}
					result = context_.read_operand( item, 1 );
				}
				push( ir::tcgen05_operand_kind::predicate, ir::width::b1,
				    result.index );
				group( ir::tcgen05_group_kind::scalar, 1 );
				return {};
			}

			check_result written_register()
			{
				if ( !next( tcgen05_item::scalar ) )
				{
					return mismatch();
				}
				const auto& item = take_scalar();
				const auto* reg = std::get_if<register_id>( &item.value );
				if ( reg == nullptr )
				{
					return lift_context::failure(
					    item.span, "expected a register" );
				}
				if ( auto checked = context_.check_register( { *reg, item.span },
				         operand_role::exact, { type_class::bit, 32 } );
				    !checked )
				{
					return checked;
				}
				push(
				    ir::tcgen05_operand_kind::output, ir::width::b32, reg->index );
				group( ir::tcgen05_group_kind::scalar, 1 );
				return {};
			}

			check_result registers( std::size_t count, bool written )
			{
				if ( !next( tcgen05_item::vector ) )
				{
					return mismatch();
				}
				++item_;
				const auto& list = operation_.vectors[ vector_++ ];
				if ( list.registers.size() != count )
				{
					return lift_context::failure( list.span,
					    "'" + name_ + "' expects " + std::to_string( count )
					        + ( count == 1 ? " register" : " registers" ) );
				}
				for ( const auto& reg : list.registers )
				{
					if ( auto checked = context_.check_register( reg,
					         operand_role::exact, { type_class::bit, 32 } );
					    !checked )
					{
						return checked;
					}
					push( written ? ir::tcgen05_operand_kind::output
					              : ir::tcgen05_operand_kind::input,
					    ir::width::b32,
					    written ? reg.id.index
					            : context_.read_register( reg.id ).index );
				}
				group( ir::tcgen05_group_kind::vector,
				    static_cast<std::uint8_t>( count ) );
				return {};
			}

			ir::tcgen05_instruction take()
			{
				result_.opcode = std::move( name_ );
				result_.qualifiers = lower_qualifiers( operation_.qualifiers );
				return std::move( result_ );
			}

			[[nodiscard]] const std::string& name() const noexcept
			{
				return name_;
			}

		private:
			const address_operand& take_address()
			{
				++item_;
				return operation_.addresses[ address_++ ];
			}

			const operand& take_scalar()
			{
				++item_;
				return operation_.scalars[ scalar_++ ];
			}

			void push(
			    ir::tcgen05_operand_kind kind, ir::width type, std::uint64_t value )
			{
				result_.operands.push_back( { kind, type, value } );
			}

			void group( ir::tcgen05_group_kind kind, std::uint8_t count )
			{
				result_.groups.push_back( { kind, count } );
			}

			lift_context& context_;
			const tcgen05_instruction& operation_;
			std::string name_;
			std::size_t item_{};
			std::size_t address_{};
			std::size_t scalar_{};
			std::size_t vector_{};
			ir::tcgen05_instruction result_;
		};

		check_result lower_mma( lift_context& context, const tcgen05_qualifiers& qualifiers,
		    tcgen05_lowering& lowering )
		{
			check_result checked = lowering.tensor_address();
			const bool tensor_a = lowering.next( tcgen05_item::address );
			if ( checked )
			{
				checked
				    = tensor_a ? lowering.tensor_address() : lowering.value( 64 );
			}
			if ( checked && qualifiers.ashift && !tensor_a )
			{
				return lowering.fail( "'" + lowering.name()
				    + "' requires the A matrix in Tensor Memory ([a-tmem])" );
			}
			if ( checked )
			{
				checked = lowering.value( 64 );
			}
			if ( checked && qualifiers.decompress )
			{
				checked = lowering.tensor_address();
			}
			if ( checked && qualifiers.sparse )
			{
				checked = lowering.tensor_address();
			}
			if ( checked )
			{
				checked = lowering.value( 32 );
			}
			if ( !checked )
			{
				return checked;
			}
			if ( qualifiers.weight_stationary )
			{
				checked = lowering.predicate();
				if ( checked && !lowering.done() )
				{
					checked = lowering.value( 64 );
				}
				return checked;
			}
			if ( is_block_scaled( qualifiers.kind ) )
			{
				checked = lowering.tensor_address();
				if ( checked )
				{
					checked = lowering.tensor_address();
				}
				return checked ? lowering.predicate() : checked;
			}
			if ( lowering.next( tcgen05_item::vector ) )
			{
				checked = lowering.registers( qualifiers.cta_group * 4u, false );
			}
			if ( checked )
			{
				checked = lowering.predicate();
			}
			if ( !checked || lowering.done() )
			{
				return checked;
			}
			if ( qualifiers.kind != tcgen05_kind::f16
			    && qualifiers.kind != tcgen05_kind::tf32 )
			{
				return lowering.mismatch();
			}
			if ( !provides_target_features(
			         context.program().header.target, scale_input_targets ) )
			{
				return lowering.fail( "'" + lowering.name()
				    + "' with scale-input-d requires target "
				    + target_list( scale_input_targets ) );
			}
			return lowering.constant( 15, "scale-input-d" );
		}
	}

	std::span<const instruction_rule> tcgen05_rules()
	{
		return tcgen05_catalog().rules();
	}

	instruction_view describe( const tcgen05_instruction& value )
	{
		const auto* rule = tcgen05_catalog().find( spelling( value.qualifiers ) );
		return { rule != nullptr ? rule : &unknown_rule, {}, 0, {} };
	}

	lower_result lower( lift_context& context, const tcgen05_instruction& operation )
	{
		auto name = spelling( operation.qualifiers );
		if ( tcgen05_catalog().find( name ) == nullptr )
		{
			return lift_context::failure( operation.modifier_span,
			    "unsupported tcgen05 instruction '" + name + "'" );
		}
		const auto& qualifiers = operation.qualifiers;
		tcgen05_lowering lowering( context, operation, std::move( name ) );
		check_result checked;
		switch ( qualifiers.operation )
		{
		case tcgen05_operation::alloc:
			checked = lowering.memory_address(
			    qualifiers.space == tcgen05_space::generic ? memory_space::generic
			                                               : memory_space::shared );
			if ( checked )
			{
				checked = lowering.value( 32 );
			}
			break;
		case tcgen05_operation::dealloc:
			checked = lowering.value( 32 );
			if ( checked )
			{
				checked = lowering.value( 32 );
			}
			break;
		case tcgen05_operation::relinquish_alloc_permit:
		case tcgen05_operation::wait_load:
		case tcgen05_operation::wait_store:
		case tcgen05_operation::fence_before:
		case tcgen05_operation::fence_after:
			break;
		case tcgen05_operation::load:
			if ( qualifiers.sparse_compress )
			{
				// mdata (ceil(num / 32) registers), cdata (num / 2), {redval,} [taddr].
				checked
				    = lowering.registers( ( qualifiers.repeat + 31u ) / 32u, true );
				if ( checked )
				{
					checked
					    = lowering.registers( qualifiers.repeat / 2u, true );
				}
				if ( checked && qualifiers.reduce )
				{
					checked = lowering.written_register();
				}
				if ( checked )
				{
					checked = lowering.tensor_address();
				}
				break;
			}
			[[fallthrough]];
		case tcgen05_operation::store:
		{
			const bool load = qualifiers.operation == tcgen05_operation::load;
			const auto count = register_count( qualifiers.shape, qualifiers.repeat );
			if ( load )
			{
				checked = lowering.registers( count, true );
			}
			if ( checked && qualifiers.reduce )
			{
				checked = lowering.written_register();
			}
			if ( checked )
			{
				checked = lowering.tensor_address();
			}
			if ( checked && qualifiers.shape == tcgen05_shape::s16x32bx2 )
			{
				checked = lowering.constant( 0x7fffffff, "immHalfSplitoff" );
			}
			if ( checked && !load )
			{
				checked = lowering.registers( count, false );
			}
			break;
		}
		case tcgen05_operation::copy:
			checked = lowering.tensor_address();
			if ( checked )
			{
				checked = lowering.value( 64 );
			}
			break;
		case tcgen05_operation::shift:
			checked = lowering.tensor_address();
			break;
		case tcgen05_operation::commit:
			checked = lowering.memory_address(
			    qualifiers.space == tcgen05_space::generic ? memory_space::generic
			                                               : memory_space::shared );
			if ( checked && qualifiers.cta_mask != tcgen05_cta_mask::none )
			{
				checked = lowering.value(
				    qualifiers.cta_mask == tcgen05_cta_mask::cluster_32b ? 32
				                                                         : 16 );
			}
			break;
		case tcgen05_operation::mma:
			checked = lower_mma( context, qualifiers, lowering );
			break;
		}
		if ( checked && !lowering.done() )
		{
			checked = lowering.mismatch();
		}
		if ( !checked )
		{
			return std::unexpected( checked.error() );
		}
		return lowering.take();
	}
}
