#include "families.hh"
#include "mbarrier.hh"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// Each 8x2x2 block is one warp. Every member must execute the collective,
		// so the mask is all lanes unguarded, c under @p and ~c under @!p
		// (bit l of c guards lane l).
		constexpr std::size_t warp_size = 32;
		constexpr std::size_t warp_count = thread_count / warp_size;
		using patterns = std::array<std::uint32_t, warp_count>;

		constexpr patterns partial_patterns{ 0xffffffffu, 0x00000000u, 0x0000ffffu,
		    0xffff0000u, 0xaaaaaaaau, 0x55555555u, 0x0f0f0f0fu, 0x80000001u, 0x7ffffffeu,
		    0x12345678u, 0xedcba987u, 0x00000001u };
		// Each lane must participate with its xor-1 neighbour.
		constexpr patterns paired_patterns{ 0xffffffffu, 0x00000000u, 0x0000ffffu,
		    0x33333333u, 0xccccccccu, 0x0f0f0f0fu, 0xf0f0f0f0u, 0x3c3c3c3cu, 0xc0000003u,
		    0x00ff00ffu, 0x0000000fu, 0xfffffff0u };
		// Whole-warp guards for immediate member masks, CTA barriers and legacy
		// collectives: without .sync, keep every source live and the warp converged.
		constexpr patterns uniform_patterns{ 0xffffffffu, 0x00000000u, 0xffffffffu,
		    0x00000000u, 0xffffffffu, 0x00000000u, 0xffffffffu, 0x00000000u, 0xffffffffu,
		    0x00000000u, 0xffffffffu, 0x00000000u };

		constexpr std::uint64_t sentinel32 = output_sentinel & mask( 32 );

		std::uint64_t data_value( std::size_t thread )
		{
			constexpr std::array<std::uint64_t, 8> special{ 0, 1, 0x7fffffff,
			    0x80000000, 0xffffffff, 0x80000001, 0x8000000000000000ull,
			    0xffffffffffffffffull };
			if ( thread % 3 == 0 )
			{
				return special[ thread / 3 % special.size() ];
			}
			auto value = thread * 0x9e3779b97f4a7c15ull;
			value ^= value >> 29;
			return value * 0xbf58476d1ce4e5b9ull;
		}

		input lane_input(
		    const patterns& guards, std::size_t thread, std::uint64_t a, std::uint64_t b )
		{
			const auto pattern = guards[ thread / warp_size ];
			return { a, b, pattern, ( pattern >> ( thread % warp_size ) ) & 1u };
		}

		template <typename Value>
		std::vector<input> warp_inputs( const patterns& guards, Value value )
		{
			std::vector<input> result;
			result.reserve( thread_count );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				result.push_back(
				    lane_input( guards, thread, value( thread ), 0 ) );
			}
			return result;
		}

		std::uint32_t executing_lanes(
		    std::span<const input> inputs, std::size_t thread, unsigned guard_mode )
		{
			const auto base = thread - thread % warp_size;
			std::uint32_t lanes = 0;
			for ( std::size_t lane = 0; lane < warp_size; ++lane )
			{
				if ( is_active( inputs[ base + lane ], guard_mode ) )
				{
					lanes |= std::uint32_t{ 1 } << lane;
				}
			}
			return lanes;
		}

		template <typename Compute>
		reference_function collective_reference( Compute compute )
		{
			return [ compute = std::move( compute ) ]( const form& item,
			           std::span<const input> inputs, std::size_t thread,
			           unsigned guard_mode ) -> std::uint64_t
			{
				const auto initial = output_sentinel
				    & mask(
				        item.destination_bits == 64 ? 32 : item.destination_bits );
				if ( !is_active( inputs[ thread ], guard_mode ) )
				{
					return initial;
				}
				const auto lane = thread % warp_size;
				return compute( inputs.subspan( thread - lane, warp_size ),
				    executing_lanes( inputs, thread, guard_mode ), lane );
			};
		}

		void write_member_mask( std::ostream& out )
		{
			out << "\tcvt.u32.u64 %pattern, %raw_c;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 0;\n"
			    << "\tselp.b32 %mask, -1, %pattern, %dispatch;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n"
			    << "\tnot.b32 %flipped, %pattern;\n"
			    << "\tselp.b32 %mask, %flipped, %mask, %dispatch;\n";
		}

		constexpr std::string_view collective_registers
		    = "\t.reg .b32 %pattern, %flipped, %mask, %control, %r;\n\t.reg .pred %q;\n";

		// Packed forms write %r|%q and report (%q << 32) | %r.
		body_generator collective_body( bool packed )
		{
			return [ packed ]( const form& item, std::ostream& out )
			{
				write_member_mask( out );
				out << "\tshr.b64 %value, %raw_b, 32;\n\tcvt.u32.u64 %control, "
				       "%value;\n";
				if ( packed )
				{
					out << "\tmov.b32 %r, " << sentinel32
					    << ";\n\tmov.pred %q, 0;\n";
				}
				write_dispatch( out, item.instruction );
				out << "done:\n";
				if ( packed )
				{
					out << "\tcvt.u64.u32 %d, %r;\n\tselp.u64 %value, "
					       "4294967296, 0, "
					       "%q;\n\tor.b64 %d, %d, %value;\n";
				}
				write_value( out, item );
				out << "\tst.global.u64 [%out], %value;\n";
			};
		}

		form& add_collective( std::vector<form>& result, std::string spelling, scalar type,
		    std::string_view operands, unsigned result_bits, std::vector<input> boundaries,
		    reference_function reference )
		{
			const bool packed = operands.starts_with( "%r|%q" );
			auto& item = result.emplace_back( make_form( std::move( spelling ),
			    std::move( type ), operands, packed ? 64 : result_bits ) );
			item.declarations = collective_registers;
			item.boundaries = std::move( boundaries );
			item.body = collective_body( packed );
			item.reference = std::move( reference );
			return item;
		}

		// Keep j signed so .up can produce a source below lane 0 (PTX ISA 9.7.10.5/6).
		enum class shuffle_kind : std::uint8_t
		{
			up,
			down,
			butterfly,
			index,
		};

		struct shuffle_source
		{
			std::uint32_t lane{};
			bool in_range{};
		};

		shuffle_source source_lane(
		    shuffle_kind kind, std::uint32_t lane, std::uint32_t b, std::uint32_t c )
		{
			const auto offset = b & 31u;
			const auto clamp = c & 31u;
			const auto segment = ( c >> 8 ) & 31u;
			const auto max_lane
			    = static_cast<int>( ( lane & segment ) | ( clamp & ~segment ) );
			const auto min_lane = lane & segment;
			int j = 0;
			bool in_range = false;
			switch ( kind )
			{
			case shuffle_kind::up:
				j = static_cast<int>( lane ) - static_cast<int>( offset );
				in_range = j >= max_lane;
				break;
			case shuffle_kind::down:
				j = static_cast<int>( lane + offset );
				in_range = j <= max_lane;
				break;
			case shuffle_kind::butterfly:
				j = static_cast<int>( lane ^ offset );
				in_range = j <= max_lane;
				break;
			case shuffle_kind::index:
				j = static_cast<int>( min_lane | ( offset & ~segment ) );
				in_range = j <= max_lane;
				break;
			}
			return { in_range ? static_cast<std::uint32_t>( j ) : lane, in_range };
		}

		struct shuffle_operands
		{
			std::optional<std::uint32_t> value;
			std::optional<std::uint32_t> lane;
			std::optional<std::uint32_t> control;
		};

		// Input b holds the lane operand in its low half and the control operand in its high
		// half. Every executing lane picks operands whose source lane also executes.
		std::vector<input> shuffle_inputs(
		    shuffle_kind kind, const shuffle_operands& fixed, const patterns& guards )
		{
			constexpr std::array<std::uint32_t, 17> lanes{ 0, 1, 2, 3, 5, 7, 8, 15, 16,
			    17, 30, 31, 32, 33, 63, 0xffffffffu, 0x80000001u };
			constexpr std::array<std::uint32_t, 16> controls{ 0x1f, 0x0, 0x101f, 0x181f,
			    0x1c1f, 0x1e1f, 0x1f1f, 0x1000, 0x1800, 0x1f00, 0x0f, 0x1007, 0x1c03,
			    0x0817, 0xffffe0ffu, 0x12345678u };
			constexpr auto candidates = lanes.size() * controls.size();
			std::vector<input> result;
			result.reserve( thread_count );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				const auto lane = static_cast<std::uint32_t>( thread % warp_size );
				const auto pattern = guards[ thread / warp_size ];
				const auto member = ( pattern >> lane ) & 1u;
				std::uint32_t b = kind == shuffle_kind::index ? lane : 0;
				std::uint32_t c = fixed.control.value_or( 0x1f );
				for ( std::size_t attempt = 0; attempt < candidates; ++attempt )
				{
					const auto index = ( thread * 37 + attempt ) % candidates;
					const auto candidate_b
					    = fixed.lane.value_or( lanes[ index % lanes.size() ] );
					const auto candidate_c = fixed.control.value_or(
					    controls[ index / lanes.size() ] );
					const auto source
					    = source_lane( kind, lane, candidate_b, candidate_c );
					if ( ( ( pattern >> source.lane ) & 1u ) == member )
					{
						b = candidate_b;
						c = candidate_c;
						break;
					}
				}
				result.push_back( lane_input( guards, thread, data_value( thread ),
				    b | ( std::uint64_t{ c } << 32 ) ) );
			}
			return result;
		}

		// Packed forms report (in_range << 32) | d.
		reference_function shuffle_reference(
		    shuffle_kind kind, shuffle_operands fixed, bool packed )
		{
			return collective_reference(
			    [ kind, fixed, packed ]( std::span<const input> warp, std::uint32_t,
			        std::size_t lane ) -> std::uint64_t
			    {
				    const auto& self = warp[ lane ];
				    const auto source = source_lane( kind,
				        static_cast<std::uint32_t>( lane ),
				        fixed.lane.value_or( static_cast<std::uint32_t>( self.b ) ),
				        fixed.control.value_or(
				            static_cast<std::uint32_t>( self.b >> 32 ) ) );
				    const std::uint64_t value = fixed.value.value_or(
				        static_cast<std::uint32_t>( warp[ source.lane ].a ) );
				    return packed
				        ? value | ( std::uint64_t{ source.in_range } << 32 )
				        : value;
			    } );
		}

		void add_shuffles( std::vector<form>& result )
		{
			struct shuffle_spelling
			{
				std::string_view name;
				shuffle_kind kind;
				std::uint32_t clamp;
			};
			constexpr std::array spellings{
			    shuffle_spelling{ "up", shuffle_kind::up, 0 },
			    shuffle_spelling{ "down", shuffle_kind::down, 31 },
			    shuffle_spelling{ "bfly", shuffle_kind::butterfly, 31 },
			    shuffle_spelling{ "idx", shuffle_kind::index, 31 } };
			const auto type = make_scalar( 'b', 32 );
			for ( const auto& [ name, kind, clamp ] : spellings )
			{
				auto spelling = "shfl." + std::string( name ) + ".b32";
				const auto add
				    = [ & ]( std::string_view operands, shuffle_operands fixed,
				          const patterns& guards ) -> form&
				{
					return add_collective( result, spelling, type, operands, 32,
					    shuffle_inputs( kind, fixed, guards ),
					    shuffle_reference(
					        kind, fixed, operands.starts_with( "%r|%q" ) ) );
				};
				add( "%d, %a, 1, 0", { std::nullopt, 1, 0 }, uniform_patterns )
				    .target = 30;
				add( "%r|%q, %a, %b, 31", { std::nullopt, std::nullopt, 31 },
				    uniform_patterns )
				    .target = 30;
				add( "%d, %a, %b, %control", {}, uniform_patterns ).target = 30;
				add( "%r|%q, %a, %b, %control", {}, uniform_patterns ).target = 30;

				spelling = "shfl.sync." + std::string( name ) + ".b32";
				add( "%d, %a, %b, %control, %mask", {}, partial_patterns );
				add( "%r|%q, %a, %b, %control, %mask", {}, partial_patterns );
				for ( const std::uint32_t width : { 32u, 16u, 8u, 4u, 2u, 1u } )
				{
					const auto control = ( ( 32 - width ) << 8 ) | clamp;
					add( "%d, %a, %b, " + std::to_string( control ) + ", %mask",
					    { std::nullopt, std::nullopt, control },
					    partial_patterns );
				}
				add( "%d, %a, %b, 2071, %mask",
				    { std::nullopt, std::nullopt, 0x0817 }, partial_patterns );
				add( "%d, %a, 3, " + std::to_string( 0x1800 | clamp )
				        + ", 0xffffffff",
				    { std::nullopt, 3, 0x1800 | clamp }, uniform_patterns );
			}
			add_collective( result, "shfl.sync.idx.b32", type,
			    "%d|_, 0x89abcdef, %b, %control, %mask", 32,
			    shuffle_inputs( shuffle_kind::index,
			        { 0x89abcdefu, std::nullopt, std::nullopt }, partial_patterns ),
			    shuffle_reference( shuffle_kind::index,
			        { 0x89abcdefu, std::nullopt, std::nullopt }, false ) );
		}

		// Bit l of each warp's predicate pattern is lane l's predicate operand.
		std::uint32_t vote_pattern( std::size_t warp, std::uint32_t guards )
		{
			switch ( warp % 6 )
			{
			case 0:
				return 0xffffffffu;
			case 1:
				return 0;
			case 2:
				return guards;
			case 3:
				return ~guards;
			case 4:
				return guards ^ 0x00010000u;
			default:
				return 0x5a5a5a5au;
			}
		}

		std::vector<input> vote_inputs( const patterns& guards )
		{
			return warp_inputs( guards,
			    [ & ]( std::size_t thread )
			    {
				    const auto warp = thread / warp_size;
				    const auto bit = ( vote_pattern( warp, guards[ warp ] )
				                         >> ( thread % warp_size ) )
				        & 1u;
				    return ( data_value( thread ) & ~std::uint64_t{ 1 } ) | bit;
			    } );
		}

		enum class vote_kind : std::uint8_t
		{
			all,
			any,
			uniform,
			ballot,
		};

		reference_function vote_reference( vote_kind kind, bool negated )
		{
			return collective_reference(
			    [ kind, negated ]( std::span<const input> warp, std::uint32_t lanes,
			        std::size_t ) -> std::uint64_t
			    {
				    std::uint32_t ballot = 0;
				    for ( std::size_t lane = 0; lane < warp_size; ++lane )
				    {
					    if ( ( lanes >> lane ) & 1u
					        && ( ( warp[ lane ].a & 1u ) != 0 ) != negated )
					    {
						    ballot |= std::uint32_t{ 1 } << lane;
					    }
				    }
				    switch ( kind )
				    {
				    case vote_kind::all:
					    return ballot == lanes;
				    case vote_kind::any:
					    return ballot != 0;
				    case vote_kind::uniform:
					    return ballot == 0 || ballot == lanes;
				    case vote_kind::ballot:
					    return ballot;
				    }
				    std::unreachable();
			    } );
		}

		void add_votes( std::vector<form>& result )
		{
			const scalar predicate{ "pred", 1, false };
			constexpr std::array modes{
			    std::pair{ std::string_view( "all" ), vote_kind::all },
			    std::pair{ std::string_view( "any" ), vote_kind::any },
			    std::pair{ std::string_view( "uni" ), vote_kind::uniform },
			    std::pair{ std::string_view( "ballot" ), vote_kind::ballot } };
			for ( const auto& [ name, kind ] : modes )
			{
				const bool ballot = kind == vote_kind::ballot;
				const auto suffix
				    = std::string( name ) + ( ballot ? ".b32" : ".pred" );
				const auto spelling = "vote.sync." + suffix;
				for ( const bool negated : { false, true } )
				{
					auto& legacy = add_collective( result, "vote." + suffix,
					    predicate, negated ? "%d, !%a" : "%d, %a",
					    ballot ? 32 : 1, vote_inputs( uniform_patterns ),
					    vote_reference( kind, negated ) );
					legacy.target = ballot ? 20 : 12;
					add_collective( result, spelling, predicate,
					    negated ? "%d, !%a, %mask" : "%d, %a, %mask",
					    ballot ? 32 : 1, vote_inputs( partial_patterns ),
					    vote_reference( kind, negated ) );
				}
				add_collective( result, spelling, predicate, "%d, %a, 0xffffffff",
				    ballot ? 32 : 1, vote_inputs( uniform_patterns ),
				    vote_reference( kind, false ) );
			}
		}

		void add_active_mask( std::vector<form>& result )
		{
			add_collective( result, "activemask.b32", make_scalar( 'b', 32 ), "%d", 32,
			    warp_inputs( partial_patterns, data_value ),
			    collective_reference(
			        []( std::span<const input>, std::uint32_t lanes,
			            std::size_t ) -> std::uint64_t { return lanes; } ) );
		}

		// PTX ISA 9.7.15.13: .add wraps to 32 bits; .min/.max compare as the instruction type.
		reference_function reduce_reference(
		    std::string_view operation, bool is_signed, std::optional<std::uint32_t> value )
		{
			return collective_reference(
			    [ operation, is_signed, value ]( std::span<const input> warp,
			        std::uint32_t lanes, std::size_t ) -> std::uint64_t
			    {
				    std::optional<std::uint32_t> total;
				    for ( std::size_t lane = 0; lane < warp_size; ++lane )
				    {
					    if ( ( ( lanes >> lane ) & 1u ) == 0 )
					    {
						    continue;
					    }
					    const auto next = value.value_or(
					        static_cast<std::uint32_t>( warp[ lane ].a ) );
					    if ( !total )
					    {
						    total = next;
						    continue;
					    }
					    const auto left = *total;
					    const bool less = is_signed
					        ? static_cast<std::int32_t>( next )
					            < static_cast<std::int32_t>( left )
					        : next < left;
					    if ( operation == "add" )
					    {
						    total = left + next;
					    }
					    else if ( operation == "min" )
					    {
						    total = less ? next : left;
					    }
					    else if ( operation == "max" )
					    {
						    total = less || next == left ? left : next;
					    }
					    else if ( operation == "and" )
					    {
						    total = left & next;
					    }
					    else if ( operation == "or" )
					    {
						    total = left | next;
					    }
					    else
					    {
						    total = left ^ next;
					    }
				    }
				    return *total;
			    } );
		}

		void add_reductions( std::vector<form>& result )
		{
			constexpr std::array spellings{ std::pair{ std::string_view( "add" ), 'u' },
			    std::pair{ std::string_view( "add" ), 's' },
			    std::pair{ std::string_view( "min" ), 'u' },
			    std::pair{ std::string_view( "min" ), 's' },
			    std::pair{ std::string_view( "max" ), 'u' },
			    std::pair{ std::string_view( "max" ), 's' },
			    std::pair{ std::string_view( "and" ), 'b' },
			    std::pair{ std::string_view( "or" ), 'b' },
			    std::pair{ std::string_view( "xor" ), 'b' } };
			for ( const auto& [ operation, kind ] : spellings )
			{
				const auto type = make_scalar( kind, 32 );
				const auto spelling
				    = "redux.sync." + std::string( operation ) + "." + type.name;
				add_collective( result, spelling, type, "%d, %a, %mask", 32,
				    warp_inputs( partial_patterns, data_value ),
				    reduce_reference( operation, type.is_signed, std::nullopt ) );
				add_collective( result, spelling, type, "%d, %a, 0xffffffff", 32,
				    warp_inputs( uniform_patterns, data_value ),
				    reduce_reference( operation, type.is_signed, std::nullopt ) );
			}
			add_collective( result, "redux.sync.add.u32", make_scalar( 'u', 32 ),
			    "%d, 2147483649, %mask", 32,
			    warp_inputs( partial_patterns, data_value ),
			    reduce_reference( "add", false, 0x80000001u ) );
		}

		// Vary only the high halves to expose truncated 64-bit comparisons.
		std::uint64_t match_value( std::size_t thread, unsigned bits )
		{
			const auto warp = thread / warp_size;
			const auto lane = thread % warp_size;
			const auto high = bits == 64 ? std::uint64_t{ 1 } << 32 : 1u;
			switch ( warp % 4 )
			{
			case 0:
				return 0x80000000u * high;
			case 1:
				return ( ( partial_patterns[ warp ] >> lane ) & 1u ) * high + 7;
			default:
				return lane * warp % 3 * high
				    + ( bits == 64 ? 0xffffffffu
				                   : ( lane % 5 == 0 ? 0xffffffffu : 0u ) );
			}
		}

		// PTX ISA 9.7.15.11: .any masks the member lanes holding the same value; .all yields
		// the member mask and true when every member holds the same value, else 0 and false.
		reference_function match_reference(
		    bool all, unsigned bits, bool report_mask, bool report_predicate )
		{
			return collective_reference(
			    [ = ]( std::span<const input> warp, std::uint32_t lanes,
			        std::size_t lane ) -> std::uint64_t
			    {
				    const auto value = warp[ lane ].a & mask( bits );
				    std::uint32_t same = 0;
				    for ( std::size_t other = 0; other < warp_size; ++other )
				    {
					    if ( ( lanes >> other ) & 1u
					        && ( warp[ other ].a & mask( bits ) ) == value )
					    {
						    same |= std::uint32_t{ 1 } << other;
					    }
				    }
				    if ( !all )
				    {
					    return same;
				    }
				    const bool equal = same == lanes;
				    if ( !report_mask )
				    {
					    return equal;
				    }
				    const std::uint64_t matched = equal ? lanes : 0;
				    return report_predicate
				        ? matched | ( std::uint64_t{ equal } << 32 )
				        : matched;
			    } );
		}

		void add_matches( std::vector<form>& result )
		{
			for ( const unsigned bits : { 32u, 64u } )
			{
				const auto type = make_scalar( 'b', bits );
				const auto inputs
				    = warp_inputs( partial_patterns, [ bits ]( std::size_t thread )
				        { return match_value( thread, bits ); } );
				const auto suffix = ".sync." + type.name;
				add_collective( result, "match.any" + suffix, type, "%d, %a, %mask",
				    32, inputs, match_reference( false, bits, true, false ) );
				add_collective( result, "match.all" + suffix, type,
				    "%r|%q, %a, %mask", 32, inputs,
				    match_reference( true, bits, true, true ) );
				add_collective( result, "match.all" + suffix, type, "%d, %a, %mask",
				    32, inputs, match_reference( true, bits, true, false ) );
				add_collective( result, "match.all" + suffix, type,
				    "%d|_, %a, %mask", 32, inputs,
				    match_reference( true, bits, true, false ) );
				add_collective( result, "match.all" + suffix, type,
				    "_|%d, %a, %mask", 1, inputs,
				    match_reference( true, bits, false, true ) );
			}
			add_collective( result, "match.any.sync.b32", make_scalar( 'b', 32 ),
			    "%d, 7, 0xffffffff", 32, warp_inputs( uniform_patterns, data_value ),
			    collective_reference(
			        []( std::span<const input>, std::uint32_t lanes,
			            std::size_t ) -> std::uint64_t { return lanes; } ) );
		}

		// The second barrier prevents overwriting a word before its xor-1 neighbour
		// reads it. Barrier IDs in b are warp-uniform; 32 threads cover the CTA.
		body_generator exchange_body()
		{
			return []( const form& item, std::ostream& out )
			{
				write_member_mask( out );
				out << "\tcvt.u32.u64 %bid, %raw_b;\n\tand.b32 %bid, %bid, 15;\n"
				    << "\tmov.u32 %count, 32;\n"
				    << "\tst.global.u64 [%out], %raw_a;\n"
				    << "\txor.b32 %temp, %index, 1;\n\tld.param.u64 %generic, "
				       "[output_ptr];\n"
				    << "\tmul.wide.u32 %offset, %temp, 8;\n"
				    << "\tadd.u64 %generic, %generic, %offset;\n"
				    << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra "
				       "positive;\n"
				    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra "
				       "negative;\n";
				const auto exchange = [ & ]( std::string_view guard )
				{
					out << '\t' << guard << item.instruction << "\n\t" << guard
					    << "ld.global.u64 %value, [%generic];\n\t" << guard
					    << item.instruction << "\n\t" << guard
					    << "st.global.u64 [%out], %value;\n\tbra done;\n";
				};
				exchange( "" );
				out << "positive:\n";
				exchange( "@%guard " );
				out << "negative:\n";
				exchange( "@!%guard " );
				out << "done:\n";
			};
		}

		reference_function exchange_reference()
		{
			return []( const form&, std::span<const input> inputs, std::size_t thread,
			           unsigned guard_mode ) -> std::uint64_t
			{
				return is_active( inputs[ thread ], guard_mode )
				    ? inputs[ thread ^ 1u ].a
				    : inputs[ thread ].a;
			};
		}

		form& add_custom( std::vector<form>& result, std::string spelling,
		    std::string_view operands, std::vector<input> boundaries, body_generator body,
		    reference_function reference )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), make_scalar( 'b', 64 ), operands ) );
			if ( operands.empty() )
			{
				item.instruction = item.spelling + ";";
			}
			item.declarations = std::string( collective_registers )
			    + "\t.reg .b32 %bid, %count, %t;\n\t.reg .pred %skip;\n";
			item.boundaries = std::move( boundaries );
			item.body = std::move( body );
			item.reference = std::move( reference );
			return item;
		}

		std::vector<input> barrier_inputs( const patterns& guards )
		{
			std::vector<input> result;
			result.reserve( thread_count );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				result.push_back( lane_input( guards, thread, data_value( thread ),
				    ( thread / warp_size * 5 + 1 ) % 16 ) );
			}
			return result;
		}

		void add_barriers( std::vector<form>& result )
		{
			constexpr std::array barriers{ std::pair{ "bar.sync", "0" },
			    std::pair{ "bar.sync", "%bid" }, std::pair{ "bar.sync", "1, 32" },
			    std::pair{ "bar.sync", "%bid, %count" },
			    std::pair{ "bar.cta.sync", "0" },
			    std::pair{ "bar.cta.sync", "15, %count" },
			    std::pair{ "barrier.sync", "0" },
			    std::pair{ "barrier.sync", "%bid, 32" },
			    std::pair{ "barrier.sync.aligned", "0" },
			    std::pair{ "barrier.sync.aligned", "%bid" },
			    std::pair{ "barrier.cta.sync", "2" },
			    std::pair{ "barrier.cta.sync.aligned", "0, %count" } };
			for ( const auto& [ spelling, operands ] : barriers )
			{
				add_custom( result, spelling, operands,
				    barrier_inputs( uniform_patterns ), exchange_body(),
				    exchange_reference() );
			}
			add_custom( result, "bar.warp.sync", "%mask",
			    barrier_inputs( paired_patterns ), exchange_body(),
			    exchange_reference() );
			add_custom( result, "bar.warp.sync", "0xffffffff",
			    barrier_inputs( uniform_patterns ), exchange_body(),
			    exchange_reference() );
		}

		// Barrier guards are warp-uniform; bit 0 of c supplies %condition.
		std::vector<input> barrier_reduce_inputs()
		{
			std::vector<input> result;
			result.reserve( thread_count );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				const auto pattern = partial_patterns[ thread / warp_size ];
				result.push_back( { data_value( thread ), 0,
				    ( pattern >> ( thread % warp_size ) ) & 1u,
				    uniform_patterns[ thread / warp_size ] & 1u } );
			}
			return result;
		}

		reference_function barrier_reduce_reference(
		    std::string_view operation, bool negated )
		{
			return collective_reference(
			    [ operation, negated ]( std::span<const input> warp, std::uint32_t,
			        std::size_t ) -> std::uint64_t
			    {
				    std::uint64_t count = 0;
				    for ( const auto& values : warp )
				    {
					    count += ( ( values.c & 1u ) != 0 ) != negated ? 1 : 0;
				    }
				    if ( operation == "popc" )
				    {
					    return count;
				    }
				    return operation == "and" ? count == warp_size : count != 0;
			    } );
		}

		void add_barrier_reductions( std::vector<form>& result )
		{
			constexpr std::string_view spellings[]{
			    "bar.red", "bar.cta.red", "barrier.red", "barrier.cta.red" };
			for ( const auto spelling : spellings )
			{
				const bool named = spelling.starts_with( "barrier" );
				for ( const std::string_view operation : { "popc", "and", "or" } )
				{
					const bool count = operation == "popc";
					const auto opcode = std::string( spelling ) + "."
					    + std::string( operation ) + ( named ? ".aligned" : "" )
					    + ( count ? ".u32" : ".pred" );
					for ( const bool negated : { false, true } )
					{
						if ( negated && named )
						{
							continue;
						}
						auto& item = result.emplace_back( make_form( opcode,
						    count ? make_scalar( 'u', 32 )
						          : scalar{ "pred", 1, false },
						    negated ? "%d, 0, !%condition"
						            : "%d, 0, %condition" ) );
						item.boundaries = barrier_reduce_inputs();
						item.reference = barrier_reduce_reference(
						    operation, negated );
					}
				}
			}
		}

		std::vector<input> numbered_reduce_inputs()
		{
			auto result = barrier_reduce_inputs();
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				result[ thread ].b = ( thread / warp_size * 5 + 1 ) % 16;
			}
			return result;
		}

		constexpr std::string_view numbered_barrier_setup
		    = "\tcvt.u32.u64 %bid, %raw_b;\n\tand.b32 %bid, %bid, 15;\n\tmov.u32 %count, "
		      "32;\n";

		// Odd lanes reach the barrier through a second copy of the instruction, which only
		// unaligned barriers allow.
		body_generator divergent_body()
		{
			return []( const form& item, std::ostream& out )
			{
				out << numbered_barrier_setup
				    << "\tand.b32 %t, %index, 1;\n\tsetp.eq.u32 %skip, %t, 1;\n"
				    << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra "
				       "positive;\n"
				    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra "
				       "negative;\n";
				const auto copies
				    = [ & ]( std::string_view guard, std::string_view odd )
				{
					out << "\t@%skip bra " << odd << ";\n\t" << guard
					    << item.instruction << "\n\tbra done;\n"
					    << odd << ":\n\t" << guard << item.instruction
					    << "\n\tbra done;\n";
				};
				copies( "", "odd_plain" );
				out << "positive:\n";
				copies( "@%guard ", "odd_positive" );
				out << "negative:\n";
				copies( "@!%guard ", "odd_negative" );
				write_result( out, item );
			};
		}

		void add_numbered_barrier_reductions( std::vector<form>& result )
		{
			struct numbered
			{
				std::string_view opcode;
				std::string_view operands;
				std::string_view operation;
				bool negated;
			};
			constexpr std::array spellings{
			    numbered{ "barrier.red.popc.u32", "%d, 0, %condition", "popc", false },
			    numbered{
			        "barrier.red.popc.u32", "%d, %bid, 32, !%condition", "popc", true },
			    numbered{ "barrier.red.and.pred", "%d, 3, %condition", "and", false },
			    numbered{ "barrier.red.and.pred", "%d, %bid, %count, !%condition",
			        "and", true },
			    numbered{ "barrier.red.or.pred", "%d, %bid, %condition", "or", false },
			    numbered{ "barrier.red.or.pred", "%d, 9, 32, %condition", "or", false },
			    numbered{ "barrier.cta.red.popc.u32", "%d, 15, %count, %condition",
			        "popc", false },
			    numbered{
			        "barrier.cta.red.popc.u32", "%d, %bid, !%condition", "popc", true },
			    numbered{
			        "barrier.cta.red.and.pred", "%d, 0, 32, %condition", "and", false },
			    numbered{
			        "barrier.cta.red.and.pred", "%d, %bid, !%condition", "and", true },
			    numbered{ "barrier.cta.red.or.pred", "%d, 4, !%condition", "or", true },
			    numbered{ "barrier.cta.red.or.pred", "%d, %bid, %count, %condition",
			        "or", false },
			    numbered{ "bar.red.popc.u32", "%d, 5, %condition", "popc", false },
			    numbered{ "bar.red.popc.u32", "%d, 0, 32, !%condition", "popc", true },
			    numbered{
			        "bar.red.and.pred", "%d, %bid, %count, %condition", "and", false },
			    numbered{ "bar.red.or.pred", "%d, %bid, !%condition", "or", true },
			    numbered{
			        "bar.cta.red.popc.u32", "%d, %bid, %condition", "popc", false },
			    numbered{
			        "bar.cta.red.and.pred", "%d, 7, 32, !%condition", "and", true },
			    numbered{
			        "bar.cta.red.or.pred", "%d, 12, %count, %condition", "or", false },
			    numbered{ "barrier.red.popc.aligned.u32", "%d, 1, 32, %condition",
			        "popc", false },
			    numbered{ "barrier.red.and.aligned.pred", "%d, %bid, !%condition",
			        "and", true },
			    numbered{ "barrier.cta.red.or.aligned.pred",
			        "%d, 0, %count, %condition", "or", false },
			    numbered{ "barrier.cta.red.popc.aligned.u32", "%d, 2, %condition",
			        "popc", false } };
			for ( const auto& [ opcode, operands, operation, negated ] : spellings )
			{
				auto& item = result.emplace_back( make_form( std::string( opcode ),
				    operation == "popc" ? make_scalar( 'u', 32 )
				                        : scalar{ "pred", 1, false },
				    operands ) );
				item.declarations
				    = "\t.reg .b32 %bid, %count, %t;\n\t.reg .pred %skip;\n";
				item.boundaries = numbered_reduce_inputs();
				item.body = []( const form& value, std::ostream& out )
				{
					out << numbered_barrier_setup;
					write_standard_body( value, out );
				};
				item.reference = barrier_reduce_reference( operation, negated );
			}
			for ( const auto& [ opcode, operands, operation, negated ] :
			    { numbered{
			          "barrier.red.popc.u32", "%d, %bid, %condition", "popc", false },
			        numbered{ "barrier.cta.red.and.pred", "%d, 6, 32, !%condition",
			            "and", true },
			        numbered{
			            "barrier.red.or.pred", "%d, 0, %condition", "or", false } } )
			{
				auto& item = result.emplace_back( make_form( std::string( opcode ),
				    operation == "popc" ? make_scalar( 'u', 32 )
				                        : scalar{ "pred", 1, false },
				    operands ) );
				item.declarations
				    = "\t.reg .b32 %bid, %count, %t;\n\t.reg .pred %skip;\n";
				item.boundaries = numbered_reduce_inputs();
				item.body = divergent_body();
				item.reference = barrier_reduce_reference( operation, negated );
			}
		}

		// Warp 1 contains only NaNs; warps 2 and 3 contain none.
		std::uint64_t float_value( std::size_t thread )
		{
			constexpr std::array<std::uint32_t, 16> special{ 0x00000000u, 0x80000000u,
			    0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00001u, 0x7f800001u,
			    0x00000001u, 0x80000001u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu,
			    0xff7fffffu, 0x40490fdbu, 0xc0490fdbu, 0x00800000u };
			const auto warp = thread / warp_size;
			const auto lane = thread % warp_size;
			if ( warp == 1 )
			{
				return lane % 2 == 0 ? 0x7fc00000u : 0xff800001u + lane;
			}
			auto value = special[ ( lane * 7 + warp ) % special.size() ];
			if ( ( warp == 2 || warp == 3 ) && ( value & 0x7fffffffu ) > 0x7f800000u )
			{
				value = 0xc2000000u + static_cast<std::uint32_t>( lane );
			}
			if ( warp >= 6 && lane % 3 == 1 )
			{
				value = static_cast<std::uint32_t>( data_value( thread ) );
			}
			return value;
		}

		// PTX ISA 9.7.15.13: +0.0 > -0.0. Ignore NaNs unless all inputs are NaN;
		// with .NaN, any NaN suffices. Both cases return the canonical NaN.
		reference_function float_reduce_reference( bool maximum, bool absolute, bool nan )
		{
			return collective_reference(
			    [ = ]( std::span<const input> warp, std::uint32_t lanes,
			        std::size_t ) -> std::uint64_t
			    {
				    constexpr std::uint32_t canonical_nan = 0x7fffffffu;
				    bool saw_nan = false;
				    std::optional<std::uint32_t> best;
				    const auto key = []( std::uint32_t bits )
				    {
					    // Orders non-NaN floats like their values, with -0 below +0.
					    return ( bits & 0x80000000u ) != 0 ? ~bits
					                                       : bits | 0x80000000u;
				    };
				    for ( std::size_t lane = 0; lane < warp_size; ++lane )
				    {
					    if ( ( ( lanes >> lane ) & 1u ) == 0 )
					    {
						    continue;
					    }
					    auto bits
					        = static_cast<std::uint32_t>( warp[ lane ].a );
					    if ( absolute )
					    {
						    bits &= 0x7fffffffu;
					    }
					    if ( ( bits & 0x7fffffffu ) > 0x7f800000u )
					    {
						    saw_nan = true;
						    continue;
					    }
					    if ( !best
					        || ( maximum ? key( bits ) > key( *best )
					                     : key( bits ) < key( *best ) ) )
					    {
						    best = bits;
					    }
				    }
				    if ( !best || ( nan && saw_nan ) )
				    {
					    return canonical_nan;
				    }
				    return *best;
			    } );
		}

		// Doc-derived: .f32 needs sm_100a/sm_100f, which the test GPU cannot run.
		void add_float_reductions( std::vector<form>& result )
		{
			const auto type = make_scalar( 'f', 32 );
			for ( const bool maximum : { false, true } )
			{
				for ( const bool nan : { false, true } )
				{
					for ( const bool absolute : { false, true } )
					{
						const auto spelling = std::string( "redux.sync." )
						    + ( maximum ? "max" : "min" )
						    + ( absolute ? ".abs" : "" )
						    + ( nan ? ".NaN" : "" ) + ".f32";
						for ( const auto* mask : { "%mask", "0xffffffff" } )
						{
							const bool uniform
							    = std::string_view( mask ) != "%mask";
							auto& item = add_collective( result,
							    spelling, type,
							    std::string( "%d, %a, " ) + mask, 32,
							    warp_inputs( uniform ? uniform_patterns
							                         : partial_patterns,
							        float_value ),
							    float_reduce_reference(
							        maximum, absolute, nan ) );
							item.target = 100;
							item.target_variant = 'f';
							item.doc_derived = true;
						}
					}
				}
			}
		}

		// mbarrier.init defaults to layout v0.
		void add_layout_checks( std::vector<form>& result )
		{
			struct layout_spelling
			{
				std::string_view opcode;
				std::string_view address;
				bool v1;
			};
			constexpr std::array spellings{
			    layout_spelling{
			        "mbarrier.check_layout.layout::v0.shared::cta.b64", "%bar", false },
			    layout_spelling{ "mbarrier.check_layout.layout::v1.shared::cta.b64",
			        "%bar_wide", true },
			    layout_spelling{
			        "mbarrier.check_layout.layout::v0.b64", "%bar_generic", false },
			    layout_spelling{
			        "mbarrier.check_layout.layout::v1.b64", "%bar_generic", true } };
			for ( const auto& [ opcode, address, v1 ] : spellings )
			{
				auto& item = result.emplace_back(
				    make_form( std::string( opcode ), make_scalar( 'b', 64 ),
				        "%d, [" + std::string( address ) + "]", 1 ) );
				item.target = 90;
				item.declarations = std::string( lane_declarations );
				item.boundaries = lane_inputs();
				item.body = []( const form& value, std::ostream& out )
				{
					write_lane_setup( out );
					out << "\tmbarrier.init.shared::cta.b64 [%bar], 1;\n";
					write_standard_body( value, out );
				};
				item.reference = lane_reference(
				    [ v1 ]( const form&, const input&,
				        std::size_t ) -> std::uint64_t { return v1 ? 0 : 1; } );
			}
		}

		// PTX ISA 9.7.15.15 leaves the leader unspecified. Hardware elects the
		// lowest lane in the member mask.
		reference_function elect_reference( bool packed )
		{
			return collective_reference(
			    [ packed ]( std::span<const input>, std::uint32_t lanes,
			        std::size_t lane ) -> std::uint64_t
			    {
				    const auto leader
				        = static_cast<std::uint64_t>( std::countr_zero( lanes ) );
				    const std::uint64_t elected = lane == leader ? 1 : 0;
				    return packed ? ( elected << 32 ) | leader : elected;
			    } );
		}

		void add_elections( std::vector<form>& result )
		{
			const auto spelling = std::string( "elect.sync" );
			add_collective( result, spelling, make_scalar( 'b', 32 ), "%r|%q, %mask",
			    32, warp_inputs( partial_patterns, data_value ),
			    elect_reference( true ) )
			    .target = 90;
			add_collective( result, spelling, make_scalar( 'b', 32 ), "_|%d, %mask", 1,
			    warp_inputs( partial_patterns, data_value ), elect_reference( false ) )
			    .target = 90;
			add_collective( result, spelling, make_scalar( 'b', 32 ),
			    "%r|%q, 0xffffffff", 32, warp_inputs( uniform_patterns, data_value ),
			    elect_reference( true ) )
			    .target = 90;
		}

		reference_function exit_reference()
		{
			return []( const form&, std::span<const input> inputs, std::size_t thread,
			           unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = inputs[ thread ];
				return is_active( values, guard_mode ) ? values.a : values.b;
			};
		}

		reference_function first_input_reference()
		{
			return []( const form&, std::span<const input> inputs, std::size_t thread,
			           unsigned ) -> std::uint64_t { return inputs[ thread ].a; };
		}

		body_generator exit_body()
		{
			return []( const form& item, std::ostream& out )
			{
				out << "\tst.global.u64 [%out], %raw_a;\n";
				write_dispatch( out, item.instruction );
				out << "done:\n\tst.global.u64 [%out], %raw_b;\n";
			};
		}

		// Guards are always 0 or 1, so the instruction is unreachable at runtime.
		body_generator unreachable_body()
		{
			return []( const form& item, std::ostream& out )
			{
				out << "\tst.global.u64 [%out], %raw_a;\n\tsetp.lt.u64 %skip, "
				       "%raw_guard, 2;\n"
				    << "\t@%skip bra done;\n";
				write_dispatch( out, item.instruction );
				out << "done:\n";
			};
		}

		// Fences and sleeps have no result; each thread reloads only its own word.
		body_generator reload_body( std::string_view setup )
		{
			return [ setup ]( const form& item, std::ostream& out )
			{
				out << setup << "\tst.global.u64 [%out], %raw_a;\n";
				write_dispatch( out, item.instruction );
				out << "done:\n\tld.global.u64 %value, [%out];\n"
				    << "\txor.b64 %value, %value, %raw_b;\n\tst.global.u64 [%out], "
				       "%value;\n";
			};
		}

		reference_function reload_reference()
		{
			return []( const form&, std::span<const input> inputs, std::size_t thread,
			           unsigned ) -> std::uint64_t
			{ return inputs[ thread ].a ^ inputs[ thread ].b; };
		}

		std::vector<input> plain_inputs()
		{
			std::vector<input> result;
			result.reserve( thread_count );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				result.push_back( { data_value( thread ),
				    data_value( thread + 7 ) ^ 0x5555u, 0, thread / 3 % 2 } );
			}
			return result;
		}

		// The single warp completes a 32-thread barrier without waiting.
		void add_barrier_arrivals( std::vector<form>& result )
		{
			constexpr std::string_view setup
			    = "\tcvt.u32.u64 %bid, %raw_b;\n\tand.b32 %bid, %bid, 15;\n"
			      "\tmov.u32 %count, 32;\n";
			constexpr std::array arrivals{ std::pair{ "bar.arrive", "1, 32" },
			    std::pair{ "bar.arrive", "%bid, %count" },
			    std::pair{ "bar.cta.arrive", "15, 32" },
			    std::pair{ "barrier.arrive", "%bid, 32" },
			    std::pair{ "barrier.arrive.aligned", "0, %count" },
			    std::pair{ "barrier.cta.arrive", "2, %count" },
			    std::pair{ "barrier.cta.arrive.aligned", "%bid, 32" } };
			for ( const auto& [ spelling, operands ] : arrivals )
			{
				add_custom( result, spelling, operands,
				    barrier_inputs( uniform_patterns ), reload_body( setup ),
				    reload_reference() );
			}
		}

		void add_control( std::vector<form>& result )
		{
			for ( const std::string_view fence :
			    { "membar.cta", "membar.gl", "membar.sys", "fence.sc.cta",
			        "fence.sc.gpu", "fence.sc.sys", "fence.acq_rel.cta",
			        "fence.acq_rel.gpu", "fence.acq_rel.sys", "fence.cta", "fence.gpu",
			        "fence.sys", "fence.proxy.alias", "membar.proxy.alias" } )
			{
				add_custom( result, std::string( fence ), {}, plain_inputs(),
				    reload_body( {} ), reload_reference() );
			}
			// Fences without a cluster launch order within the implicit one-CTA cluster.
			for ( const std::string_view fence :
			    { "fence.acquire.cta", "fence.acquire.cluster", "fence.acquire.gpu",
			        "fence.acquire.sys", "fence.release.cta", "fence.release.cluster",
			        "fence.release.gpu", "fence.release.sys",
			        "fence.proxy.alias.acquire.sys", "fence.proxy.alias.release.sys",
			        "membar.proxy.async", "fence.mbarrier_init.release.cluster",
			        "fence.acquire.sync_restrict::shared::cluster.cluster",
			        "fence.release.sync_restrict::shared::cta.cluster",
			        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster."
			        "cluster",
			        "fence.proxy.async::generic.release.sync_restrict::shared::cta."
			        "cluster",
			        "fence.proxy.async::generic.release.sync_restrict::shared::cluster:"
			        ":"
			        "read.cluster",
			        "fence.alias.sync_restrict::read.release.sys" } )
			{
				add_custom( result, std::string( fence ), {}, plain_inputs(),
				    reload_body( {} ), reload_reference() )
				    .target = 90;
			}
			for ( const std::string_view fence :
			    { "fence.proxy.generic::fabric.alias.acquire.sys",
			        "fence.proxy.generic::fabric.alias.release.sys",
			        "fence.proxy.fabric::generic.alias.acquire.sys",
			        "fence.proxy.fabric::generic.alias.release.sys",
			        "fence.proxy.fabric::fabric.alias.acquire.sys",
			        "fence.proxy.fabric::fabric.alias.release.sys" } )
			{
				add_custom( result, std::string( fence ), {}, plain_inputs(),
				    reload_body( {} ), reload_reference() )
				    .target = 100;
			}
			for ( const auto& [ spelling, operand ] : { std::pair{ "pmevent", "0" },
			          std::pair{ "pmevent", "15" }, std::pair{ "pmevent.mask", "0" },
			          std::pair{ "pmevent.mask", "0xffff" },
			          std::pair{ "pmevent.mask", "0x5a" } } )
			{
				add_custom( result, spelling, operand, plain_inputs(),
				    reload_body( {} ), reload_reference() );
			}
			// setmaxnreg needs an entry register count and uniform guards.
			// A preceding decrease returns registers to the CTA pool so the
			// matching increase cannot block.
			struct register_limit_form
			{
				std::string_view spelling;
				std::string_view count;
				std::string_view setup;
			};
			for ( const auto& [ spelling, count, setup ] :
			    { register_limit_form{ "setmaxnreg.dec.sync.aligned.u32", "32", "" },
			        register_limit_form{ "setmaxnreg.inc.sync.aligned.u32", "64",
			            "\tsetmaxnreg.dec.sync.aligned.u32 32;\n" },
			        register_limit_form{
			            "setmaxnreg.inc.sync.aligned.u32", "64", "" } } )
			{
				auto& item = add_custom( result, std::string( spelling ), count,
				    barrier_inputs( uniform_patterns ), reload_body( setup ),
				    reload_reference() );
				item.target = 120;
				item.target_variant = 'f';
				item.entry_directives = ".maxnreg 64\n";
			}
			constexpr std::string_view sleep_setup
			    = "\tcvt.u32.u64 %t, %raw_a;\n\tand.b32 %t, %t, 1023;\n";
			add_custom( result, "nanosleep.u32", "%t", plain_inputs(),
			    reload_body( sleep_setup ), reload_reference() );
			for ( const std::string_view duration : { "100", "0", "0xffffffff" } )
			{
				add_custom( result, "nanosleep.u32", duration, plain_inputs(),
				    reload_body( {} ), reload_reference() );
			}
			for ( const std::string_view action :
			    { "griddepcontrol.launch_dependents", "griddepcontrol.wait" } )
			{
				add_custom( result, std::string( action ), {}, plain_inputs(),
				    reload_body( {} ), reload_reference() )
				    .target = 90;
			}
			add_custom(
			    result, "exit", {}, plain_inputs(), exit_body(), exit_reference() );
			for ( const std::string_view never : { "trap", "brkpt" } )
			{
				add_custom( result, std::string( never ), {}, plain_inputs(),
				    unreachable_body(), first_input_reference() );
			}
		}
	}

	std::vector<form> warp_forms()
	{
		std::vector<form> result;
		add_shuffles( result );
		add_votes( result );
		add_active_mask( result );
		add_reductions( result );
		add_matches( result );
		add_barriers( result );
		add_barrier_arrivals( result );
		add_barrier_reductions( result );
		add_numbered_barrier_reductions( result );
		add_float_reductions( result );
		add_layout_checks( result );
		add_elections( result );
		add_control( result );
		return result;
	}
}
