// Recreated from the PTX ISA 9.5 documentation; tensor overrides are not executed
// on hardware (require sm_107f).
#include "bulk.hh"

#include "mbarrier.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		using row = std::array<std::uint8_t, 64>;

		// Each lane owns a 128-byte aligned destination at %bulk, a source at %bulk_src, and
		// with a scratch block the global row %row and the 128-byte tensor-map slot
		// %slotmap; %block holds the block's address and %in_base the inputs' address.
		// %src64 is the 64-bit shared source address and %wslot/%wsrc the slot and source
		// of lane %wlane of the thread's warp.
		constexpr std::string_view bulk_declarations
		    = "\t.shared .align 128 .b8 bulk_window[8192];\n"
		      "\t.reg .b32 %bulk, %bulk_src, %size2, %k0, %k1, %k2, %k3, %k4, %low32;\n"
		      "\t.reg .b32 %target, %rdst, %rbar, %e0, %e1, %wsrc, %wlane;\n"
		      "\t.reg .b64 %block, %row, %map, %pol, %word, %left, %right, %wslot;\n"
		      "\t.reg .b64 %slotmap, %in_base, %gsrc, %src64, %gbulk, %m0, %m1, %m2, %m3;\n"
		      "\t.reg .b16 %mask, %o0, %o1, %o2;\n"
		      "\t.reg .pred %q, %expecting, %wmore;\n";

		void write_bulk_setup( std::ostream& out )
		{
			out << "\tshl.b32 %temp, %lane, 7;\n\tmov.u32 %bulk, bulk_window;\n"
			    << "\tadd.u32 %bulk, %bulk, %temp;\n\tadd.u32 %bulk_src, %bulk, 4096;\n"
			    << "\tld.param.u64 %block, [payload];\n\tmul.wide.u32 %offset, %index, "
			    << bulk::row_bytes << ";\n\tadd.u64 %row, %block, "
			    << bulk::scratch_offset
			    << ";\n\tadd.u64 %row, %row, %offset;\n\tcvt.u32.u64 %low32, %raw_c;\n"
			    << "\tcvt.u32.u64 %size2, %raw_c;\n\tand.b32 %size2, %size2, 16;\n"
			    << "\tadd.u32 %size2, %size2, 16;\n\tmul.wide.u32 %offset, %index, "
			    << bulk::map_bytes << ";\n\tadd.u64 %slotmap, %block, "
			    << bulk::slot_offset << ";\n\tadd.u64 %slotmap, %slotmap, %offset;\n"
			    << "\tmul.wide.u32 %offset, %index, 32;\n\tsub.u64 %in_base, %in, "
			       "%offset;\n"
			    << "\tcvt.u64.u32 %src64, %bulk_src;\n\tcvta.shared.u64 %gsrc, "
			       "%src64;\n"
			    << "\tcvt.u64.u32 %gbulk, %bulk;\n\tcvta.shared.u64 %gbulk, %gbulk;\n";
		}

		std::string fill_destination()
		{
			std::string result
			    = "\tmov.b64 %word, " + std::to_string( output_sentinel ) + ";\n";
			for ( unsigned index = 0; index < 8; ++index )
			{
				result += "\tst.shared.u64 [%bulk+" + std::to_string( 8 * index )
				    + "], %word;\n";
			}
			return result + "\tfence.proxy.async.shared::cta;\n";
		}

		constexpr std::string_view fill_source
		    = "\tst.shared.u64 [%bulk_src], %raw_a;\n\tst.shared.u64 [%bulk_src+8], "
		      "%raw_b;\n"
		      "\tst.shared.u64 [%bulk_src+16], %raw_c;\n\tnot.b64 %word, %raw_a;\n"
		      "\tst.shared.u64 [%bulk_src+24], %word;\n\tfence.proxy.async.shared::cta;\n";

		// %value = XOR of rotl(word i, i) over `words` words at `address`.
		std::string fold( std::string_view space, std::string_view address, unsigned words )
		{
			std::ostringstream out;
			out << "\tmov.u64 %value, 0;\n";
			for ( unsigned index = 0; index < words; ++index )
			{
				out << "\tld." << space << ".u64 %word, [" << address << "+"
				    << 8 * index << "];\n";
				if ( index != 0 )
				{
					out << "\tshl.b64 %left, %word, " << index
					    << ";\n\tshr.b64 %right, %word, " << 64 - index
					    << ";\n\tor.b64 %word, %left, %right;\n";
				}
				out << "\txor.b64 %value, %value, %word;\n";
			}
			return out.str();
		}

		std::uint64_t word_at( const row& value, std::size_t index )
		{
			std::uint64_t result = 0;
			for ( std::size_t byte = 0; byte < 8; ++byte )
			{
				result |= std::uint64_t{ value[ 8 * index + byte ] }
				    << ( 8 * byte );
			}
			return result;
		}

		void set_word( row& value, std::size_t index, std::uint64_t word )
		{
			for ( std::size_t byte = 0; byte < 8; ++byte )
			{
				value[ 8 * index + byte ]
				    = static_cast<std::uint8_t>( word >> ( 8 * byte ) );
			}
		}

		std::uint64_t folded( const row& value, unsigned words )
		{
			std::uint64_t result = 0;
			for ( unsigned index = 0; index < words; ++index )
			{
				result ^= std::rotl(
				    word_at( value, index ), static_cast<int>( index ) );
			}
			return result;
		}

		row sentinel_row()
		{
			row result{};
			for ( std::size_t index = 0; index < 8; ++index )
			{
				set_word( result, index, output_sentinel );
			}
			return result;
		}

		row input_row( const input& values )
		{
			row result{};
			set_word( result, 0, values.a );
			set_word( result, 1, values.b );
			set_word( result, 2, values.c );
			set_word( result, 3, values.guard );
			return result;
		}

		row source_row( const input& values )
		{
			row result{};
			set_word( result, 0, values.a );
			set_word( result, 1, values.b );
			set_word( result, 2, values.c );
			set_word( result, 3, ~values.a );
			return result;
		}

		using row_compute = std::function<std::uint64_t(
		    std::span<const input> launch_inputs, std::size_t thread, bool active )>;

		form& add_form( std::vector<form>& result, std::string spelling,
		    std::string_view operands, std::string setup, std::string epilogue,
		    row_compute compute, unsigned target = 90 )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), make_scalar( 'u', 64 ), operands ) );
			item.declarations
			    = std::string( lane_declarations ) + std::string( bulk_declarations );
			item.boundaries = lane_inputs();
			item.target = target;
			item.bulk_scratch = true;
			item.body
			    = [ setup = std::move( setup ), epilogue = std::move( epilogue ) ](
			          const form& probe, std::ostream& out )
			{
				write_lane_setup( out );
				write_bulk_setup( out );
				out << setup;
				write_dispatch( out, probe.instruction );
				out << "done:\n" << epilogue << "\tst.global.u64 [%out], %value;\n";
			};
			item.reference
			    = [ compute = std::move( compute ) ]( const form&,
			          std::span<const input> launch_inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{
				return compute( launch_inputs, thread,
				    is_active( launch_inputs[ thread ], guard_mode ) );
			};
			return item;
		}

		// Completes the lane's barrier of one: active lanes expect `bytes` of transactions.
		std::string await_transactions( std::string_view bytes )
		{
			std::ostringstream out;
			out << "\t@%active mbarrier.arrive.expect_tx.shared.b64 %state, [%bar], "
			    << bytes
			    << ";\n\t@!%active mbarrier.arrive.shared.b64 %state, [%bar];\n";
			write_spin( out, "%state", "spin" );
			return out.str();
		}

		constexpr std::string_view barrier_setup
		    = "\tmbarrier.init.shared.b64 [%bar], 1;\n";
		constexpr std::string_view complete_tx = ".mbarrier::complete_tx::bytes";
		constexpr std::string_view create_policy
		    = "\tcreatepolicy.fractional.L2::evict_last.b64 %pol;\n";

		struct hint
		{
			std::string_view qualifier;
			std::string_view operand;
			std::string_view setup;
		};

		constexpr std::array<hint, 2> hints{
		    hint{}, hint{ ".L2::cache_hint", ", %pol", create_policy } };

		std::size_t size_bytes( std::string_view size, const input& values )
		{
			return size == "16" ? 16 : size == "32" ? 32 : ( values.c & 16 ) + 16;
		}

		void copy_in_forms( std::vector<form>& result )
		{
			for ( const auto& hinted : hints )
			{
				for ( const std::string_view destination :
				    { ".shared::cluster", ".shared::cta" } )
				{
					for ( const std::string_view size :
					    { "16", "32", "%size2" } )
					{
						add_form( result,
						    "cp.async.bulk" + std::string( destination )
						        + ".global" + std::string( complete_tx )
						        + std::string( hinted.qualifier ),
						    "[%bulk], [%in], " + std::string( size )
						        + ", [%bar]"
						        + std::string( hinted.operand ),
						    fill_destination()
						        + std::string( barrier_setup )
						        + std::string( hinted.setup ),
						    await_transactions( size )
						        + fold( "shared", "%bulk", 8 ),
						    [ size ]( std::span<const input> launch_inputs,
						        std::size_t thread,
						        bool active ) -> std::uint64_t
						    {
							    const auto& values
							        = launch_inputs[ thread ];
							    auto target = sentinel_row();
							    if ( active )
							    {
								    const auto source
								        = input_row( values );
								    for ( std::size_t index = 0;
								        index < size_bytes(
								            size, values );
								        ++index )
								    {
									    target[ index ]
									        = source[ index ];
								    }
							    }
							    return folded( target, 8 );
						    } );
					}
				}
			}
		}

		constexpr std::string_view await_group
		    = "\tcp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;\n";

		// Mask bit i selects byte i in every 16-byte chunk. Other bytes stay zero.
		void copy_out_forms( std::vector<form>& result )
		{
			for ( const auto& hinted : hints )
			{
				for ( const std::string_view size : { "16", "32", "%size2" } )
				{
					add_form( result,
					    "cp.async.bulk.global.shared::cta.bulk_group"
					        + std::string( hinted.qualifier ),
					    "[%row], [%bulk_src], " + std::string( size )
					        + std::string( hinted.operand ),
					    std::string( fill_source )
					        + std::string( hinted.setup ),
					    std::string( await_group )
					        + fold( "global", "%row", 8 ),
					    [ size ]( std::span<const input> launch_inputs,
					        std::size_t thread, bool active ) -> std::uint64_t
					    {
						    const auto& values = launch_inputs[ thread ];
						    row target{};
						    if ( active )
						    {
							    const auto source
							        = source_row( values );
							    for ( std::size_t index = 0;
							        index < size_bytes( size, values );
							        ++index )
							    {
								    target[ index ]
								        = source[ index ];
							    }
						    }
						    return folded( target, 8 );
					    } );
				}
				add_form(
				    result,
				    "cp.async.bulk.global.shared::cta.bulk_group"
				        + std::string( hinted.qualifier ) + ".cp_mask",
				    "[%row], [%bulk_src], 32" + std::string( hinted.operand )
				        + ", %mask",
				    std::string( fill_source ) + std::string( hinted.setup )
				        + "\tcvt.u16.u64 %mask, %raw_b;\n",
				    std::string( await_group ) + fold( "global", "%row", 8 ),
				    []( std::span<const input> launch_inputs, std::size_t thread,
				        bool active ) -> std::uint64_t
				    {
					    const auto& values = launch_inputs[ thread ];
					    row target{};
					    if ( active )
					    {
						    const auto source = source_row( values );
						    for ( std::size_t index = 0; index < 32;
						        ++index )
						    {
							    if ( ( values.b >> ( index % 16 ) )
							        & 1 )
							    {
								    target[ index ]
								        = source[ index ];
							    }
						    }
					    }
					    return folded( target, 8 );
				    },
				    100 );
			}
		}

		enum class reduction : std::uint8_t
		{
			add,
			minimum,
			maximum,
			increment,
			decrement,
			bitwise_and,
			bitwise_or,
			bitwise_xor,
		};

		struct reduce_entry
		{
			reduction operation{};
			std::string_view name;
			// 'b', 'u', 's', 'f' (IEEE) or 'h' (bfloat16).
			char kind{};
			unsigned bits{};
			bool no_flush{};
		};

		constexpr std::array<std::string_view, 8> reduction_names{
		    "add", "min", "max", "inc", "dec", "and", "or", "xor" };

		std::string type_name( const reduce_entry& entry )
		{
			if ( entry.kind == 'h' )
			{
				return "bf16";
			}
			return std::string( 1, entry.kind ) + std::to_string( entry.bits );
		}

		// Exact binary16/bfloat16 values and round-to-nearest-even of a normal or zero
		// result, which the masked float inputs guarantee.
		double small_float(
		    std::uint64_t bits, unsigned mantissa, int bias, unsigned width )
		{
			const auto exponent = static_cast<int>(
			    ( bits >> mantissa ) & ( ( 1u << ( width - 1 - mantissa ) ) - 1 ) );
			const auto fraction
			    = static_cast<double>( ( bits & ( ( 1u << mantissa ) - 1 ) )
			        | ( std::uint64_t{ 1 } << mantissa ) );
			const auto magnitude = std::ldexp(
			    fraction, exponent - bias - static_cast<int>( mantissa ) );
			return ( bits >> ( width - 1 ) ) & 1 ? -magnitude : magnitude;
		}

		std::uint64_t round_small(
		    double value, unsigned mantissa, int bias, unsigned width )
		{
			if ( value == 0 )
			{
				return 0;
			}
			const bool negative = value < 0;
			int exponent = 0;
			std::frexp( std::fabs( value ), &exponent );
			--exponent;
			auto scaled = std::nearbyint( std::ldexp(
			    std::fabs( value ), static_cast<int>( mantissa ) - exponent ) );
			if ( scaled == std::ldexp( 1.0, static_cast<int>( mantissa ) + 1 ) )
			{
				scaled /= 2;
				++exponent;
			}
			const auto fraction = static_cast<std::uint64_t>( scaled )
			    - ( std::uint64_t{ 1 } << mantissa );
			return ( std::uint64_t{ negative } << ( width - 1 ) )
			    | ( static_cast<std::uint64_t>( exponent + bias ) << mantissa )
			    | fraction;
		}

		// PTX ISA 9.7.10.28.4.2: one element of the reduction; .inc/.dec wrap within [0, src].
		std::uint64_t reduce_element(
		    const reduce_entry& entry, std::uint64_t old, std::uint64_t source )
		{
			const auto width = entry.kind == 'h' ? 16 : entry.bits;
			const auto mask_bits = mask( width );
			old &= mask_bits;
			source &= mask_bits;
			if ( entry.kind == 'f' || entry.kind == 'h' )
			{
				if ( width == 32 )
				{
					const auto value = std::bit_cast<float>(
					                       static_cast<std::uint32_t>( old ) )
					    + std::bit_cast<float>(
					        static_cast<std::uint32_t>( source ) );
					return std::bit_cast<std::uint32_t>( value );
				}
				if ( width == 64 )
				{
					return std::bit_cast<std::uint64_t>(
					    std::bit_cast<double>( old )
					    + std::bit_cast<double>( source ) );
				}
				const unsigned mantissa = entry.kind == 'h' ? 7 : 10;
				const int bias = entry.kind == 'h' ? 127 : 15;
				const auto left = small_float( old, mantissa, bias, 16 );
				const auto right = small_float( source, mantissa, bias, 16 );
				switch ( entry.operation )
				{
				case reduction::add:
					return round_small( left + right, mantissa, bias, 16 );
				case reduction::minimum:
					return right < left ? source : old;
				default:
					return left < right ? source : old;
				}
			}
			const auto as_signed = [ & ]( std::uint64_t value )
			{ return static_cast<std::int64_t>( extend( value, width, true ) ); };
			const bool is_signed = entry.kind == 's';
			const bool less
			    = is_signed ? as_signed( source ) < as_signed( old ) : source < old;
			switch ( entry.operation )
			{
			case reduction::add:
				return ( old + source ) & mask_bits;
			case reduction::minimum:
				return less ? source : old;
			case reduction::maximum:
				return less ? old : source;
			case reduction::increment:
				return old >= source ? 0 : old + 1;
			case reduction::decrement:
				return old == 0 || old > source ? source : old - 1;
			case reduction::bitwise_and:
				return old & source;
			case reduction::bitwise_or:
				return old | source;
			case reduction::bitwise_xor:
				return old ^ source;
			}
			return old;
		}

		void reduce_bytes( const reduce_entry& entry, row& target, const row& source,
		    std::size_t first, std::size_t source_first, std::size_t bytes )
		{
			const std::size_t width = ( entry.kind == 'h' ? 16 : entry.bits ) / 8;
			for ( std::size_t offset = 0; offset < bytes; offset += width )
			{
				std::uint64_t old = 0;
				std::uint64_t value = 0;
				for ( std::size_t byte = 0; byte < width; ++byte )
				{
					old |= std::uint64_t{ target[ first + offset + byte ] }
					    << ( 8 * byte );
					value |= std::uint64_t{ source[ source_first + offset
					             + byte ] }
					    << ( 8 * byte );
				}
				const auto reduced = reduce_element( entry, old, value );
				for ( std::size_t byte = 0; byte < width; ++byte )
				{
					target[ first + offset + byte ]
					    = static_cast<std::uint8_t>( reduced >> ( 8 * byte ) );
				}
			}
		}

		// Float elements keep their sign and get an exponent that keeps every sum exact in
		// binary64 and finite and normal in the element type.
		std::pair<std::uint64_t, std::uint64_t> float_masks( const reduce_entry& entry )
		{
			if ( entry.kind == 'h' )
			{
				return { 0x87ff87ff87ff87ffull, 0x3800380038003800ull };
			}
			switch ( entry.bits )
			{
			case 16:
				return { 0x8fff8fff8fff8fffull, 0x3000300030003000ull };
			case 32:
				return { 0x87ffffff87ffffffull, 0x3800000038000000ull };
			default:
				return { 0x80ffffffffffffffull, 0x3f00000000000000ull };
			}
		}

		bool is_float( const reduce_entry& entry )
		{
			return entry.kind == 'f' || entry.kind == 'h';
		}

		std::uint64_t shape_word( const reduce_entry& entry, std::uint64_t word )
		{
			if ( !is_float( entry ) )
			{
				return word;
			}
			const auto [ keep, set ] = float_masks( entry );
			return ( word & keep ) | set;
		}

		std::string reduce_setup( const reduce_entry& entry, std::string_view space,
		    std::string_view address, std::string_view fence )
		{
			std::ostringstream out;
			const auto shape = [ & ]( std::string_view value )
			{
				out << "\tmov.b64 %word, " << value << ";\n";
				if ( is_float( entry ) )
				{
					const auto [ keep, set ] = float_masks( entry );
					out << "\tand.b64 %word, %word, " << keep
					    << ";\n\tor.b64 %word, %word, " << set << ";\n";
				}
			};
			constexpr std::array<std::string_view, 4> initial{
			    "%raw_b", "%raw_c", "%left", "%right" };
			out << "\txor.b64 %left, %raw_b, %raw_c;\n\tnot.b64 %right, %raw_c;\n";
			for ( std::size_t index = 0; index < initial.size(); ++index )
			{
				shape( initial[ index ] );
				out << "\tst." << space << ".u64 [" << address << "+" << 8 * index
				    << "], %word;\n";
			}
			out << "\tfence.proxy.async" << fence << ";\n\tnot.b64 %left, %raw_a;\n";
			constexpr std::array<std::string_view, 4> sources{
			    "%raw_a", "%raw_b", "%raw_c", "%left" };
			for ( std::size_t index = 0; index < sources.size(); ++index )
			{
				shape( sources[ index ] );
				out << "\tst.shared.u64 [%bulk_src+" << 8 * index << "], %word;\n";
			}
			out << "\tfence.proxy.async.shared::cta;\n";
			return out.str();
		}

		std::pair<row, row> reduce_rows( const reduce_entry& entry, const input& values )
		{
			row target{};
			set_word( target, 0, shape_word( entry, values.b ) );
			set_word( target, 1, shape_word( entry, values.c ) );
			set_word( target, 2, shape_word( entry, values.b ^ values.c ) );
			set_word( target, 3, shape_word( entry, ~values.c ) );
			row source{};
			set_word( source, 0, shape_word( entry, values.a ) );
			set_word( source, 1, shape_word( entry, values.b ) );
			set_word( source, 2, shape_word( entry, values.c ) );
			set_word( source, 3, shape_word( entry, ~values.a ) );
			return { target, source };
		}

		// The .redOp/type table of PTX ISA 9.7.10.28.4.2 for a .global destination.
		void reduce_forms( std::vector<form>& result )
		{
			using enum reduction;
			constexpr std::array<reduce_entry, 28> global{ { { add, "add", 'u', 32 },
			    { add, "add", 's', 32 }, { add, "add", 'u', 64 },
			    { add, "add", 'f', 32 }, { add, "add", 'f', 64 },
			    { add, "add", 'f', 16, true }, { add, "add", 'h', 16, true },
			    { add, "add", 'f', 32, true }, { minimum, "min", 'u', 32 },
			    { minimum, "min", 's', 32 }, { minimum, "min", 'u', 64 },
			    { minimum, "min", 's', 64 }, { minimum, "min", 'f', 16 },
			    { minimum, "min", 'h', 16 }, { maximum, "max", 'u', 32 },
			    { maximum, "max", 's', 32 }, { maximum, "max", 'u', 64 },
			    { maximum, "max", 's', 64 }, { maximum, "max", 'f', 16 },
			    { maximum, "max", 'h', 16 }, { increment, "inc", 'u', 32 },
			    { decrement, "dec", 'u', 32 }, { bitwise_and, "and", 'b', 32 },
			    { bitwise_and, "and", 'b', 64 }, { bitwise_or, "or", 'b', 32 },
			    { bitwise_or, "or", 'b', 64 }, { bitwise_xor, "xor", 'b', 32 },
			    { bitwise_xor, "xor", 'b', 64 } } };
			for ( const std::string_view scope : { "", ".relaxed.cta",
			          ".relaxed.cluster", ".relaxed.gpu", ".relaxed.sys" } )
			{
				for ( const auto& hinted : hints )
				{
					const auto prefix = "cp.reduce.async.bulk"
					    + std::string( scope )
					    + ".global.shared::cta.bulk_group"
					    + std::string( hinted.qualifier ) + ".";
					for ( const auto& entry : global )
					{
						add_form( result,
						    prefix + std::string( entry.name )
						        + ( entry.no_flush ? ".noftz." : "." )
						        + type_name( entry ),
						    "[%row], [%bulk_src], 32"
						        + std::string( hinted.operand ),
						    reduce_setup(
						        entry, "global", "%row", ".global" )
						        + std::string( hinted.setup ),
						    std::string( await_group )
						        + fold( "global", "%row", 8 ),
						    [ entry ]( std::span<const input> launch_inputs,
						        std::size_t thread,
						        bool active ) -> std::uint64_t
						    {
							    auto [ target, source ] = reduce_rows(
							        entry, launch_inputs[ thread ] );
							    if ( active )
							    {
								    reduce_bytes( entry, target,
								        source, 0, 0, 32 );
							    }
							    return folded( target, 8 );
						    } );
					}
				}
			}
		}

		std::uint64_t record_a(
		    std::span<const input> launch_inputs, std::size_t thread, bool )
		{
			return launch_inputs[ thread ].a;
		}

		// Prefetches have no observable effect; the probe reads its input afterwards.
		void prefetch_forms( std::vector<form>& result )
		{
			add_form( result, "cp.async.bulk.prefetch.L2.global", "[%in], 32", {},
			    "\tld.global.u64 %value, [%in];\n", record_a );
			add_form( result, "cp.async.bulk.prefetch.L2.global", "[%in], %size2", {},
			    "\tld.global.u64 %value, [%in];\n", record_a );
			add_form( result, "cp.async.bulk.prefetch.L2.global.L2::cache_hint",
			    "[%in], 32, %pol", std::string( create_policy ),
			    "\tld.global.u64 %value, [%in];\n", record_a );
			auto& evict = result.emplace_back(
			    make_form( "cp.async.bulk.prefetch.L2.global.L2::evict_last",
			        make_scalar( 'u', 32 ), "[%in], 32" ) );
			evict.target = 107;
			evict.target_variant = 'f';
			evict.doc_derived = true;
		}

		row copied_row( const input& values, std::size_t bytes, std::size_t first = 0 )
		{
			row target{};
			const auto source = source_row( values );
			for ( std::size_t index = first; index < first + bytes; ++index )
			{
				target[ index ] = source[ index ];
			}
			return target;
		}

		// Bulk async-groups: commit_group closes a copy into a group, wait_group N leaves at
		// most N groups pending, and .read lets the source be overwritten once read.
		void group_forms( std::vector<form>& result )
		{
			constexpr std::string_view first = "\tcp.async.bulk.global.shared::cta."
			                                   "bulk_group [%row], [%bulk_src], 16;\n";
			constexpr std::string_view second
			    = "\tcp.async.bulk.global.shared::cta.bulk_group "
			      "[%row+16], [%bulk_src+16], 16;\n";
			constexpr std::string_view commit = "\tcp.async.bulk.commit_group;\n";
			const auto both = []( std::span<const input> launch_inputs,
			                      std::size_t thread, bool ) -> std::uint64_t
			{ return folded( copied_row( launch_inputs[ thread ], 32 ), 8 ); };
			add_form( result, "cp.async.bulk.commit_group", "",
			    std::string( fill_source ) + std::string( first )
			        + std::string( second ),
			    "\t@!%active cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group "
			    "0;\n"
			        + fold( "global", "%row", 8 ),
			    both );
			const auto grouped = std::string( fill_source ) + std::string( first )
			    + std::string( commit ) + std::string( second ) + std::string( commit );
			for ( const std::string_view pending : { "0", "5" } )
			{
				add_form( result, "cp.async.bulk.wait_group", pending, grouped,
				    "\tcp.async.bulk.wait_group 0;\n" + fold( "global", "%row", 8 ),
				    both );
			}
			add_form( result, "cp.async.bulk.wait_group", "1", grouped,
			    "\t@!%active cp.async.bulk.wait_group 0;\n"
			        + fold( "global", "%row", 2 ),
			    []( std::span<const input> launch_inputs, std::size_t thread,
			        bool ) -> std::uint64_t
			    { return folded( copied_row( launch_inputs[ thread ], 16 ), 2 ); } );
			// After .read N the first group's source is overwritten; its copy keeps a and b.
			constexpr std::string_view overwrite
			    = "\tst.shared.u64 [%bulk_src], %raw_c;\n\tst.shared.u64 "
			      "[%bulk_src+8], "
			      "%raw_c;\n";
			for ( const std::string_view pending : { "0", "1" } )
			{
				add_form( result, "cp.async.bulk.wait_group.read", pending, grouped,
				    "\t@!%active cp.async.bulk.wait_group.read 0;\n"
				        + std::string( overwrite )
				        + "\tcp.async.bulk.wait_group 0;\n"
				        + fold( "global", "%row", 8 ),
				    both );
			}
		}

		// Each proxy fence orders generic writes before an async-proxy access to the same
		// space; lanes that skip it run it unpredicated.
		void fence_forms( std::vector<form>& result )
		{
			for ( const std::string_view space :
			    { "", ".shared::cta", ".shared::cluster" } )
			{
				const auto fence = "fence.proxy.async" + std::string( space );
				add_form( result, fence, "",
				    "\tst.shared.u64 [%bulk_src], %raw_a;\n\tst.shared.u64 "
				    "[%bulk_src+8], "
				    "%raw_b;\n",
				    "\t@!%active " + fence
				        + ";\n\tcp.async.bulk.global.shared::cta.bulk_group "
				          "[%row], "
				          "[%bulk_src], 16;\n"
				        + std::string( await_group ) + fold( "global", "%row", 8 ),
				    []( std::span<const input> launch_inputs, std::size_t thread,
				        bool ) -> std::uint64_t
				    {
					    return folded(
					        copied_row( launch_inputs[ thread ], 16 ), 8 );
				    } );
			}
			constexpr reduce_entry add32{ reduction::add, "add", 'u', 32 };
			add_form( result, "fence.proxy.async.global", "",
			    "\tst.global.u64 [%row], %raw_b;\n\tst.global.u64 [%row+8], %raw_c;\n"
			    "\tst.shared.u64 [%bulk_src], %raw_a;\n\tst.shared.u64 [%bulk_src+8], "
			    "%raw_b;\n"
			    "\tfence.proxy.async.shared::cta;\n",
			    "\t@!%active fence.proxy.async.global;\n\tcp.reduce.async.bulk.global."
			    "shared::cta.bulk_group.add.u32 [%row], [%bulk_src], 16;\n"
			        + std::string( await_group ) + fold( "global", "%row", 8 ),
			    [ add32 ]( std::span<const input> launch_inputs, std::size_t thread,
			        bool ) -> std::uint64_t
			    {
				    const auto& values = launch_inputs[ thread ];
				    row target{};
				    set_word( target, 0, values.b );
				    set_word( target, 1, values.c );
				    reduce_bytes( add32, target, source_row( values ), 0, 0, 16 );
				    return folded( target, 8 );
			    } );
		}

		// %k0 selects the column; the remaining coordinates encode thread %index.
		std::string tensor_coordinates( unsigned rank, std::size_t map, bool scratch )
		{
			std::ostringstream out;
			out << "\tadd.u64 %map, %block, " << map * bulk::map_bytes << ";\n";
			const unsigned row_words = scratch ? 16 : 4;
			if ( rank == 1 )
			{
				out << "\tand.b32 %k0, %low32, " << ( scratch ? 3 : 1 )
				    << ";\n\tshl.b32 %k0, %k0, " << ( scratch ? 2 : 1 )
				    << ";\n\tmul.lo.u32 %temp, %index, " << row_words
				    << ";\n\tadd.u32 %k0, %k0, %temp;\n";
				return out.str();
			}
			out << "\tand.b32 %k0, %low32, 3;\n\tshl.b32 %k0, %k0, "
			    << ( scratch ? 2 : 1 ) << ";\n";
			if ( !scratch )
			{
				out << "\tsub.s32 %k0, %k0, 2;\n";
			}
			switch ( rank )
			{
			case 2:
				out << "\tmov.u32 %k1, %index;\n";
				break;
			case 3:
				out << "\tand.b32 %k1, %index, 31;\n\tshr.u32 %k2, %index, 5;\n";
				break;
			case 4:
				out << "\tand.b32 %k1, %index, 7;\n\tshr.u32 %k2, %index, 3;\n"
				       "\tand.b32 %k2, %k2, 3;\n\tshr.u32 %k3, %index, 5;\n";
				break;
			default:
				out << "\tand.b32 %k1, %index, 7;\n\tshr.u32 %k2, %index, 3;\n"
				       "\tand.b32 %k2, %k2, 1;\n\tshr.u32 %k3, %index, 4;\n"
				       "\tand.b32 %k3, %k3, 1;\n\tshr.u32 %k4, %index, 5;\n";
				break;
			}
			return out.str();
		}

		std::string tensor_operand( unsigned rank )
		{
			std::string result = "[%map, {";
			for ( unsigned index = 0; index < rank; ++index )
			{
				result += ( index == 0 ? "%k" : ", %k" ) + std::to_string( index );
			}
			return result + "}]";
		}

		std::string dimension( unsigned rank )
		{
			return "." + std::to_string( rank ) + "d";
		}

		// Unaligned box starts trap on sm_120. Keep 16-byte alignment even for
		// out-of-row loads (rank > 1); stores and reductions must stay in bounds.
		long long box_start( const input& values, unsigned rank, bool scratch )
		{
			const auto low = static_cast<std::uint32_t>( values.c );
			if ( rank == 1 )
			{
				return scratch ? 4 * ( low & 3 ) : 2 * ( low & 1 );
			}
			return scratch ? 4 * ( low & 3 )
			               : 2 * static_cast<long long>( low & 3 ) - 2;
		}

		// An out-of-bounds box reads as zero.
		void tensor_load_forms( std::vector<form>& result )
		{
			for ( const std::string_view destination :
			    { ".shared::cluster", ".shared::cta" } )
			{
				for ( unsigned rank = 1; rank <= 5; ++rank )
				{
					for ( const auto tile : { 0, 1, 2, 3 } )
					{
						const auto& hinted = hints[ tile / 2 ];
						add_form( result,
						    "cp.async.bulk.tensor" + dimension( rank )
						        + std::string( destination ) + ".global"
						        + ( tile % 2 != 0 ? ".tile" : "" )
						        + std::string( complete_tx )
						        + std::string( hinted.qualifier ),
						    "[%bulk], " + tensor_operand( rank )
						        + ", [%bar]"
						        + std::string( hinted.operand ),
						    fill_destination()
						        + std::string( barrier_setup )
						        + std::string( hinted.setup )
						        + tensor_coordinates(
						            rank, rank - 1, false ),
						    await_transactions( "16" )
						        + fold( "shared", "%bulk", 8 ),
						    [ rank ]( std::span<const input> launch_inputs,
						        std::size_t thread,
						        bool active ) -> std::uint64_t
						    {
							    const auto& values
							        = launch_inputs[ thread ];
							    auto target = sentinel_row();
							    if ( active )
							    {
								    const auto start = box_start(
								        values, rank, false );
								    for ( long long index = 0;
								        index < 2; ++index )
								    {
									    const auto element
									        = start + index;
									    const auto word
									        = element < 0
									            || element >= 4
									        ? 0
									        : word_at(
									              input_row(
									                  values ),
									              static_cast<
									                  std::
									                      size_t>(
									                  element ) );
									    set_word( target,
									        static_cast<
									            std::size_t>(
									            index ),
									        word );
								    }
							    }
							    return folded( target, 8 );
						    } );
					}
				}
			}
		}

		row tensor_row(
		    const input& values, unsigned rank, const reduce_entry* entry, row target )
		{
			const auto start = box_start( values, rank, true );
			const auto source = source_row( values );
			for ( long long index = 0; index < 4; ++index )
			{
				const auto element = start + index;
				if ( element < 0 || element >= 16 )
				{
					continue;
				}
				const auto offset = static_cast<std::size_t>( element ) * 4;
				if ( entry == nullptr )
				{
					for ( std::size_t byte = 0; byte < 4; ++byte )
					{
						target[ offset + byte ]
						    = source[ static_cast<std::size_t>( index ) * 4
						        + byte ];
					}
				}
				else
				{
					reduce_bytes( *entry, target, source, offset,
					    static_cast<std::size_t>( index ) * 4, 4 );
				}
			}
			return target;
		}

		void tensor_store_forms( std::vector<form>& result )
		{
			for ( unsigned rank = 1; rank <= 5; ++rank )
			{
				for ( const auto tile : { 0, 1, 2, 3 } )
				{
					const auto& hinted = hints[ tile / 2 ];
					add_form( result,
					    "cp.async.bulk.tensor" + dimension( rank )
					        + ".global.shared::cta"
					        + ( tile % 2 != 0 ? ".tile" : "" ) + ".bulk_group"
					        + std::string( hinted.qualifier ),
					    tensor_operand( rank ) + ", [%bulk_src]"
					        + std::string( hinted.operand ),
					    std::string( fill_source ) + std::string( hinted.setup )
					        + tensor_coordinates( rank, 4 + rank, true ),
					    std::string( await_group )
					        + fold( "global", "%row", 8 ),
					    [ rank ]( std::span<const input> launch_inputs,
					        std::size_t thread, bool active ) -> std::uint64_t
					    {
						    const auto& values = launch_inputs[ thread ];
						    return folded( active
						            ? tensor_row(
						                  values, rank, nullptr, row{} )
						            : row{},
						        8 );
					    } );
				}
			}
		}

		constexpr std::string_view tensor_reduce_setup
		    = "\tst.global.u64 [%row], %raw_b;\n\tst.global.u64 [%row+8], %raw_c;\n"
		      "\txor.b64 %word, %raw_b, %raw_c;\n\tst.global.u64 [%row+16], %word;\n"
		      "\tnot.b64 %word, %raw_c;\n\tst.global.u64 [%row+24], %word;\n"
		      "\tst.global.u64 [%row+32], %raw_a;\n\tnot.b64 %word, %raw_a;\n"
		      "\tst.global.u64 [%row+40], %word;\n\txor.b64 %word, %raw_a, %raw_b;\n"
		      "\tst.global.u64 [%row+48], %word;\n\tnot.b64 %word, %raw_b;\n"
		      "\tst.global.u64 [%row+56], %word;\n\tfence.proxy.async.global;\n";

		row tensor_reduce_initial( const input& values )
		{
			row target{};
			const std::array<std::uint64_t, 8> words{ values.b, values.c,
			    values.b ^ values.c, ~values.c, values.a, ~values.a,
			    values.a ^ values.b, ~values.b };
			for ( std::size_t index = 0; index < words.size(); ++index )
			{
				set_word( target, index, words[ index ] );
			}
			return target;
		}

		// The reduction type comes from the tensor map: .s32 for min/max, .u32 otherwise.
		void tensor_reduce_forms( std::vector<form>& result )
		{
			for ( std::size_t operation = 0; operation < reduction_names.size();
			    ++operation )
			{
				const auto kind = static_cast<reduction>( operation );
				const bool is_signed
				    = kind == reduction::minimum || kind == reduction::maximum;
				const reduce_entry entry{
				    kind, reduction_names[ operation ], is_signed ? 's' : 'u', 32 };
				for ( unsigned rank = 1; rank <= 5; ++rank )
				{
					for ( const auto tile : { 0, 1, 2, 3 } )
					{
						const auto& hinted = hints[ tile / 2 ];
						add_form( result,
						    "cp.reduce.async.bulk.tensor"
						        + dimension( rank ) + ".global.shared::cta."
						        + std::string( entry.name )
						        + ( tile % 2 != 0 ? ".tile" : "" )
						        + ".bulk_group"
						        + std::string( hinted.qualifier ),
						    tensor_operand( rank ) + ", [%bulk_src]"
						        + std::string( hinted.operand ),
						    std::string( fill_source )
						        + std::string( hinted.setup )
						        + std::string( tensor_reduce_setup )
						        + tensor_coordinates( rank,
						            ( is_signed ? 9 : 4 ) + rank, true ),
						    std::string( await_group )
						        + fold( "global", "%row", 8 ),
						    [ rank, entry ](
						        std::span<const input> launch_inputs,
						        std::size_t thread,
						        bool active ) -> std::uint64_t
						    {
							    const auto& values
							        = launch_inputs[ thread ];
							    const auto initial
							        = tensor_reduce_initial( values );
							    return folded( active
							            ? tensor_row( values, rank,
							                  &entry, initial )
							            : initial,
							        8 );
						    } );
					}
				}
			}
		}

		void tensor_prefetch_forms( std::vector<form>& result )
		{
			for ( unsigned rank = 1; rank <= 5; ++rank )
			{
				for ( const bool tile : { false, true } )
				{
					for ( const bool hint : { false, true } )
					{
						add_form( result,
						    "cp.async.bulk.prefetch.tensor"
						        + dimension( rank ) + ".L2.global"
						        + ( tile ? ".tile" : "" )
						        + ( hint ? ".L2::cache_hint" : "" ),
						    tensor_operand( rank )
						        + ( hint ? ", %pol" : "" ),
						    std::string( hint ? create_policy : "" )
						        + tensor_coordinates(
						            rank, rank - 1, false ),
						    "\tld.global.u64 %value, [%in];\n", record_a );
					}
				}
			}
		}

		constexpr std::string_view cluster_sync
		    = "\tbarrier.cluster.arrive;\n\tbarrier.cluster.wait;\n";
		constexpr std::array<unsigned, 3> cluster_pair{ 2, 1, 1 };

		// A shared guard per two-block cluster also guarantees warp uniformity.
		std::vector<input> pair_inputs()
		{
			auto result = lane_inputs();
			for ( std::size_t thread = 0; thread < result.size(); ++thread )
			{
				result[ thread ].guard = ( thread / 64 ) % 2;
			}
			return result;
		}

		std::size_t pair_peer( std::size_t thread )
		{
			return thread ^ 32;
		}

		std::vector<std::uint8_t> input_memory( std::span<const input> launch_inputs )
		{
			std::vector<std::uint8_t> result( launch_inputs.size() * 32 );
			for ( std::size_t thread = 0; thread < launch_inputs.size(); ++thread )
			{
				const auto bytes = input_row( launch_inputs[ thread ] );
				std::copy( bytes.begin(), bytes.begin() + 32,
				    result.begin() + 32 * thread );
			}
			return result;
		}

		// A tiled tensor in `memory`: extents and byte strides per dimension (strides[0] is
		// the element size), the box, traversal strides and the out-of-bounds fill word.
		struct tile_tensor
		{
			unsigned rank{};
			std::array<long long, 5> extents{};
			std::array<std::size_t, 5> strides{};
			std::array<long long, 5> box{};
			std::array<long long, 5> traversal{ 1, 1, 1, 1, 1 };
			std::size_t element{};
			std::size_t base{};
			std::uint32_t fill{};
		};

		// PTX ISA 5.5.3: the box elements in row-major order, dimension 0 fastest; elements
		// outside the tensor read as the fill value.
		std::vector<std::uint8_t> load_tile( const tile_tensor& tensor,
		    std::span<const std::uint8_t> memory, std::array<long long, 5> start )
		{
			std::array<long long, 5> counts{ 1, 1, 1, 1, 1 };
			long long total = 1;
			for ( unsigned dimension = 0; dimension < tensor.rank; ++dimension )
			{
				counts[ dimension ] = ( tensor.box[ dimension ]
				                          + tensor.traversal[ dimension ] - 1 )
				    / tensor.traversal[ dimension ];
				total *= counts[ dimension ];
			}
			std::vector<std::uint8_t> result;
			for ( long long linear = 0; linear < total; ++linear )
			{
				auto rest = linear;
				bool inside = true;
				std::size_t offset = tensor.base;
				for ( unsigned dimension = 0; dimension < tensor.rank; ++dimension )
				{
					const auto position = start[ dimension ]
					    + rest % counts[ dimension ]
					        * tensor.traversal[ dimension ];
					rest /= counts[ dimension ];
					inside = inside && position >= 0
					    && position < tensor.extents[ dimension ];
					offset
					    += static_cast<std::size_t>( std::max( position, 0ll ) )
					    * tensor.strides[ dimension ];
				}
				for ( std::size_t byte = 0; byte < tensor.element; ++byte )
				{
					result.push_back( inside
					        ? memory[ offset + byte ]
					        : static_cast<std::uint8_t>(
					              tensor.fill >> ( 8 * ( byte % 4 ) ) ) );
				}
			}
			return result;
		}

		tile_tensor input_tile()
		{
			return { 2, { 4, bulk::rows }, { 8, 32 }, { 2, 1 }, { 1, 1, 1, 1, 1 }, 8 };
		}

		tile_tensor input_tile3()
		{
			return { 3, { 4, 32, bulk::rows / 32 }, { 8, 32, 32 * 32 }, { 2, 1, 1 },
			    { 1, 1, 1, 1, 1 }, 8 };
		}

		row place( row target, std::span<const std::uint8_t> bytes, std::size_t first = 0 )
		{
			for ( std::size_t index = 0; index < bytes.size(); ++index )
			{
				target[ first + index ] = bytes[ index ];
			}
			return target;
		}

		std::string copy_map(
		    std::size_t map, std::string_view target, std::string_view space )
		{
			std::ostringstream out;
			out << "\tadd.u64 %map, %block, " << map * bulk::map_bytes << ";\n";
			for ( std::size_t offset = 0; offset < bulk::map_bytes; offset += 8 )
			{
				out << "\tld.global.u64 %word, [%map+" << offset << "];\n\tst."
				    << space << ".u64 [" << target << "+" << offset
				    << "], %word;\n";
			}
			return out.str();
		}

		// %k0 = 2 * (c & 1), the 16-byte aligned start column of a 2D input box.
		constexpr std::string_view column_setup = "\tcvt.u32.u64 %k0, %raw_c;\n\tand.b32 "
		                                          "%k0, %k0, 1;\n\tshl.b32 %k0, %k0, 1;\n";

		long long column( const input& values )
		{
			return 2 * static_cast<long long>( values.c & 1 );
		}

		void store_forms( std::vector<form>& result )
		{
			constexpr std::string_view sizes = "\tand.b64 %m0, %raw_c, 7;\n\tadd.u64 "
			                                   "%m0, %m0, 1;\n\tshl.b64 %m0, %m0, 3;\n"
			                                   "\tcvt.u32.u64 %e0, %m0;\n";
			for ( const std::string_view weak : { "", ".weak" } )
			{
				for ( const std::string_view space : { "", ".shared::cta" } )
				{
					for ( const std::string_view size : { "40", "%m0", "%e0" } )
					{
						add_form(
						    result,
						    "st.bulk" + std::string( weak )
						        + std::string( space ),
						    std::string(
						        space.empty() ? "[%gbulk], " : "[%bulk], " )
						        + std::string( size ) + ", 0",
						    fill_destination() + std::string( sizes ),
						    fold( "shared", "%bulk", 8 ),
						    [ size ]( std::span<const input> launch_inputs,
						        std::size_t thread,
						        bool active ) -> std::uint64_t
						    {
							    auto target = sentinel_row();
							    const std::size_t bytes = size == "40"
							        ? 40
							        : ( ( launch_inputs[ thread ].c
							                & 7 )
							              + 1 )
							            * 8;
							    for ( std::size_t index = 0;
							        active && index < bytes; ++index )
							    {
								    target[ index ] = 0;
							    }
							    return folded( target, 8 );
						    },
						    100 );
					}
				}
			}
		}

		// Both blocks must arm their barriers before either writes to its peer.
		std::string pair_setup( std::string destination )
		{
			return destination + std::string( barrier_setup )
			    + std::string( cluster_sync )
			    + "\tmov.u32 %target, %cluster_ctarank;\n\txor.b32 %target, %target, "
			      "1;\n"
			      "\tmapa.shared::cluster.u32 %rdst, %bulk, %target;\n"
			      "\tmapa.shared::cluster.u32 %rbar, %bar, %target;\n"
			      "\tand.b32 %e1, %lane, 1;\n\tshl.b32 %e1, %e1, 4;\n\tadd.u32 %e1, "
			      "%e1, 16;\n";
		}

		form& pair_form( form& item )
		{
			item.cluster = cluster_pair;
			item.boundaries = pair_inputs();
			return item;
		}

		form& uniform_form( form& item )
		{
			item.boundaries = pair_inputs();
			return item;
		}

		// .shared::cluster.shared::cta copies into the same lane window of the other block,
		// completing on that block's lane barrier (cluster-uniform guards).
		void cluster_copy_forms( std::vector<form>& result )
		{
			for ( const std::string_view size : { "16", "32", "%e1" } )
			{
				pair_form( add_form( result,
				    "cp.async.bulk.shared::cluster.shared::cta"
				        + std::string( complete_tx ),
				    "[%rdst], [%bulk_src], " + std::string( size ) + ", [%rbar]",
				    pair_setup( fill_destination() + std::string( fill_source ) ),
				    await_transactions( size ) + std::string( cluster_sync )
				        + fold( "shared", "%bulk", 8 ),
				    [ size ]( std::span<const input> launch_inputs,
				        std::size_t thread, bool active ) -> std::uint64_t
				    {
					    auto target = sentinel_row();
					    if ( active )
					    {
						    const std::size_t bytes = size == "16" ? 16
						        : size == "32"                     ? 32
						                       : 16 + 16 * ( thread & 1 );
						    const auto source = source_row(
						        launch_inputs[ pair_peer( thread ) ] );
						    target = place( target,
						        std::span( source ).first( bytes ) );
					    }
					    return folded( target, 8 );
				    } ) );
			}
		}

		// The .shared::cluster reductions of PTX ISA 9.7.10.28.4.2 into the other block; the
		// destination bytes past the 32 reduced ones keep the output sentinel.
		void cluster_reduce_forms( std::vector<form>& result )
		{
			using enum reduction;
			constexpr std::array<reduce_entry, 12> entries{
			    { { add, "add", 'u', 32 }, { add, "add", 's', 32 },
			        { add, "add", 'u', 64 }, { minimum, "min", 'u', 32 },
			        { minimum, "min", 's', 32 }, { maximum, "max", 'u', 32 },
			        { maximum, "max", 's', 32 }, { increment, "inc", 'u', 32 },
			        { decrement, "dec", 'u', 32 }, { bitwise_and, "and", 'b', 32 },
			        { bitwise_or, "or", 'b', 32 }, { bitwise_xor, "xor", 'b', 32 } } };
			for ( const std::string_view scope :
			    { "", ".relaxed.cta", ".relaxed.cluster" } )
			{
				for ( const auto& entry : entries )
				{
					pair_form( add_form( result,
					    "cp.reduce.async.bulk" + std::string( scope )
					        + ".shared::cluster.shared::cta"
					        + std::string( complete_tx ) + "."
					        + std::string( entry.name ) + "."
					        + type_name( entry ),
					    "[%rdst], [%bulk_src], 32, [%rbar]",
					    pair_setup( fill_destination()
					        + reduce_setup(
					            entry, "shared", "%bulk", ".shared::cta" ) ),
					    await_transactions( "32" ) + std::string( cluster_sync )
					        + fold( "shared", "%bulk", 8 ),
					    [ entry ]( std::span<const input> launch_inputs,
					        std::size_t thread, bool active ) -> std::uint64_t
					    {
						    const auto initial = reduce_rows(
						        entry, launch_inputs[ thread ] )
						                             .first;
						    auto target = place( sentinel_row(),
						        std::span( initial ).first( 32 ) );
						    if ( active )
						    {
							    const auto source = reduce_rows( entry,
							        launch_inputs[ pair_peer(
							            thread ) ] )
							                            .second;
							    reduce_bytes(
							        entry, target, source, 0, 0, 32 );
						    }
						    return folded( target, 8 );
					    } ) );
				}
			}
		}

		// Rank-0 lanes multicast to the same lane of the ranks in mask 1 + lane % 3; receiving
		// lanes expect the bytes.
		std::string multicast_setup( std::string_view extra )
		{
			return fill_destination() + std::string( barrier_setup )
			    + std::string( cluster_sync )
			    + "\trem.u32 %temp, %lane, 3;\n\tadd.u32 %temp, %temp, 1;\n"
			      "\tcvt.u16.u32 %mask, %temp;\n\tmov.u32 %target, %cluster_ctarank;\n"
			      "\tsetp.ne.u32 %q, %target, 0;\n"
			    + std::string( extra ) + "\t@%q bra done;\n";
		}

		std::string multicast_epilogue( std::string_view bytes )
		{
			std::ostringstream out;
			out << "\tcvt.u32.u16 %e0, %mask;\n\tshr.b32 %e0, %e0, %target;\n"
			       "\tand.b32 %e0, %e0, 1;\n\tsetp.ne.u32 %expecting, %e0, 0;\n"
			       "\tand.pred %expecting, %expecting, %active;\n"
			       "\t@%expecting mbarrier.arrive.expect_tx.shared.b64 %state, [%bar], "
			    << bytes
			    << ";\n\t@!%expecting mbarrier.arrive.shared.b64 %state, [%bar];\n";
			write_spin( out, "%state", "spin" );
			out << cluster_sync << fold( "shared", "%bulk", 8 );
			return out.str();
		}

		bool receives( std::size_t thread )
		{
			const auto mask = 1 + ( thread % 32 ) % 3;
			return ( ( mask >> ( ( thread >> 5 ) & 1 ) ) & 1 ) != 0;
		}

		void multicast_forms( std::vector<form>& result )
		{
			for ( const std::string_view width :
			    { ".multicast::cluster", ".multicast::cluster::16b" } )
			{
				for ( const auto& hinted : hints )
				{
					for ( const std::string_view size : { "16", "32" } )
					{
						pair_form( add_form( result,
						    "cp.async.bulk.shared::cluster.global"
						        + std::string( complete_tx )
						        + std::string( width )
						        + std::string( hinted.qualifier ),
						    "[%bulk], [%in], " + std::string( size )
						        + ", [%bar], %mask"
						        + std::string( hinted.operand ),
						    multicast_setup( hinted.setup ),
						    multicast_epilogue( size ),
						    [ size ]( std::span<const input> launch_inputs,
						        std::size_t thread,
						        bool active ) -> std::uint64_t
						    {
							    auto target = sentinel_row();
							    if ( active && receives( thread ) )
							    {
								    const auto source = input_row(
								        launch_inputs[ thread
								            & ~std::size_t{
								                32 } ] );
								    target = place( target,
								        std::span( source ).first(
								            size == "16" ? 16
								                         : 32 ) );
							    }
							    return folded( target, 8 );
						    } ) );
					}
				}
			}
		}

		// .ignore_oob leaves `left` leading and `right` trailing destination bytes
		// indeterminate; the probe clears them before folding.
		std::string ignored_fold()
		{
			return "\tmov.b64 %m0, -1;\n\tshl.b32 %temp, %e0, 3;\n\tshl.b64 %m0, %m0, "
			       "%temp;\n"
			       "\tsub.s32 %temp, %e0, 8;\n\tmax.s32 %temp, %temp, 0;\n\tshl.b32 "
			       "%temp, "
			       "%temp, 3;\n\tmov.b64 %m1, -1;\n\tshl.b64 %m1, %m1, %temp;\n"
			       "\tsub.s32 %temp, %e1, 8;\n\tmax.s32 %temp, %temp, 0;\n\tshl.b32 "
			       "%temp, "
			       "%temp, 3;\n\tmov.b64 %m2, -1;\n\tshr.b64 %m2, %m2, %temp;\n"
			       "\tshl.b32 %temp, %e1, 3;\n\tmov.b64 %m3, -1;\n\tshr.b64 %m3, %m3, "
			       "%temp;\n"
			       "\tld.shared.u64 %word, [%bulk];\n\tand.b64 %word, %word, %m0;\n"
			       "\tst.shared.u64 [%bulk], %word;\n\tld.shared.u64 %word, "
			       "[%bulk+8];\n"
			       "\tand.b64 %word, %word, %m1;\n\tst.shared.u64 [%bulk+8], %word;\n"
			       "\tld.shared.u64 %word, [%bulk+16];\n\tand.b64 %word, %word, %m2;\n"
			       "\tst.shared.u64 [%bulk+16], %word;\n\tld.shared.u64 %word, "
			       "[%bulk+24];\n"
			       "\tand.b64 %word, %word, %m3;\n\tst.shared.u64 [%bulk+24], %word;\n"
			    + fold( "shared", "%bulk", 8 );
		}

		void ignore_forms( std::vector<form>& result )
		{
			struct ignored
			{
				std::string_view operands;
				std::string_view setup;
			};
			constexpr std::array cases{
			    ignored{ "3, 5", "\tmov.u32 %e0, 3;\n\tmov.u32 %e1, 5;\n" },
			    ignored{ "0, 15", "\tmov.u32 %e0, 0;\n\tmov.u32 %e1, 15;\n" },
			    ignored{ "%e0, %e1",
			        "\tcvt.u32.u64 %e0, %raw_c;\n\tshr.u32 %e1, %e0, 4;\n"
			        "\tand.b32 %e0, %e0, 15;\n\tand.b32 %e1, %e1, 15;\n" } };
			for ( const auto& hinted : hints )
			{
				for ( const auto& shape : cases )
				{
					add_form( result,
					    "cp.async.bulk.shared::cta.global"
					        + std::string( complete_tx )
					        + std::string( hinted.qualifier ) + ".ignore_oob",
					    "[%bulk], [%in], 32, " + std::string( shape.operands )
					        + ", [%bar]" + std::string( hinted.operand ),
					    fill_destination() + std::string( barrier_setup )
					        + std::string( hinted.setup )
					        + std::string( shape.setup ),
					    await_transactions( "32" ) + ignored_fold(),
					    [ shape ]( std::span<const input> launch_inputs,
					        std::size_t thread, bool active ) -> std::uint64_t
					    {
						    const auto& values = launch_inputs[ thread ];
						    auto target = sentinel_row();
						    if ( active )
						    {
							    const auto source = input_row( values );
							    target = place( target,
							        std::span( source ).first( 32 ) );
						    }
						    std::size_t left = 3;
						    std::size_t right = 5;
						    if ( shape.operands == "0, 15" )
						    {
							    left = 0;
							    right = 15;
						    }
						    else if ( shape.operands != "3, 5" )
						    {
							    left = values.c & 15;
							    right = ( values.c >> 4 ) & 15;
						    }
						    for ( std::size_t index = 0; index < 32;
						        ++index )
						    {
							    if ( index < left
							        || index >= 32 - right )
							    {
								    target[ index ] = 0;
							    }
						    }
						    return folded( target, 8 );
					    } );
				}
			}
		}

		// wait_group.sync_restrict::proxy::async orders the bulk-group copy to global before
		// the async-proxy copy back; lanes that skip it run it unpredicated.
		void restricted_wait_forms( std::vector<form>& result )
		{
			for ( const std::string_view pending : { "0", "1" } )
			{
				std::string setup = std::string( fill_source ) + fill_destination()
				    + std::string( barrier_setup )
				    + "\tcp.async.bulk.global.shared::cta.bulk_group [%row], "
				      "[%bulk_src], 32;\n"
				      "\tcp.async.bulk.commit_group;\n";
				if ( pending == "1" )
				{
					setup
					    += "\tcp.async.bulk.global.shared::cta.bulk_group "
					       "[%row+32], "
					       "[%bulk_src], 16;\n\tcp.async.bulk.commit_group;\n";
				}
				std::ostringstream epilogue;
				epilogue << "\t@!%active "
				            "cp.async.bulk.wait_group.sync_restrict::proxy::async "
				         << pending << ";\n\tcp.async.bulk.shared::cta.global"
				         << complete_tx
				         << " [%bulk], [%row], 32, [%bar];\n"
				            "\tmbarrier.arrive.expect_tx.shared.b64 %state, "
				            "[%bar], 32;\n";
				write_spin( epilogue, "%state", "spin" );
				epilogue << "\tcp.async.bulk.wait_group 0;\n"
				         << fold( "shared", "%bulk", 8 );
				add_form(
				    result, "cp.async.bulk.wait_group.sync_restrict::proxy::async",
				    pending, setup, epilogue.str(),
				    []( std::span<const input> launch_inputs, std::size_t thread,
				        bool ) -> std::uint64_t
				    {
					    const auto source
					        = source_row( launch_inputs[ thread ] );
					    return folded( place( sentinel_row(),
					                       std::span( source ).first( 32 ) ),
					        8 );
				    },
				    100 );
			}
		}

		std::string load_from(
		    std::string_view map, unsigned rank, std::string_view coordinates )
		{
			return "\tcp.async.bulk.tensor." + std::to_string( rank )
			    + "d.shared::cta.global.mbarrier::complete_tx::bytes [%bulk], ["
			    + std::string( map ) + ", {" + std::string( coordinates )
			    + "}], [%bar];\n";
		}

		std::string load_from_slot( unsigned rank, std::string_view coordinates )
		{
			return load_from( "%slotmap", rank, coordinates );
		}

		constexpr std::string_view acquire_slot
		    = "\tfence.proxy.tensormap::generic.acquire.gpu [%slotmap], 128;\n";

		std::string warp_window()
		{
			return "\tmov.u32 %wsrc, bulk_window;\n\tshl.b32 %temp, %wlane, 7;\n"
			       "\tadd.u32 %wsrc, %wsrc, %temp;\n\tadd.u32 %wsrc, %wsrc, 4096;\n"
			       "\tand.b32 %temp, %index, -32;\n\tadd.u32 %temp, %temp, %wlane;\n"
			       "\tmul.wide.u32 %wslot, %temp, "
			    + std::to_string( bulk::map_bytes )
			    + ";\n\tadd.u64 %wslot, %wslot, %block;\n"
			    + "\tadd.u64 %wslot, %wslot, " + std::to_string( bulk::slot_offset )
			    + ";\n";
		}

		// On sm_120 lane i of tensormap.cp_fenceproxy copies only word i (32 bits)
		// of its own operands. Publish one lane's map at a time with uniform operands.
		std::string publish_lanes()
		{
			return "\tbar.warp.sync -1;\n\tmov.u32 %wlane, 0;\npublish:\n"
			    + warp_window()
			    + "\ttensormap.cp_fenceproxy.global.shared::cta.tensormap::generic."
			      "release.gpu."
			      "sync.aligned [%wslot], [%wsrc], 128;\n\tadd.u32 %wlane, %wlane, 1;\n"
			      "\tsetp.lt.u32 %wmore, %wlane, 32;\n\t@%wmore bra publish;\n";
		}

		row loaded_input(
		    std::span<const input> launch_inputs, long long first, long long line )
		{
			const auto memory = input_memory( launch_inputs );
			const auto bytes = load_tile( input_tile(), memory, { first, line } );
			return place( sentinel_row(), bytes );
		}

		// .sync.aligned requires uniform guards. All lanes use lane 0's map and slot
		// so their individual words form one map. Tensor fences order the generic copy.
		void tensormap_fence_forms( std::vector<form>& result )
		{
			const std::string coordinates
			    = std::string( column_setup ) + "\tmov.u32 %k1, %index;\n";
			for ( const std::string_view scope :
			    { ".cta", ".cluster", ".gpu", ".sys" } )
			{
				uniform_form( add_form( result,
				    "tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic."
				    "release"
				        + std::string( scope ) + ".sync.aligned",
				    "[%wslot], [%wsrc], 128",
				    fill_destination() + std::string( barrier_setup )
				        + "\tmov.u32 %wlane, 0;\n" + warp_window()
				        + copy_map( 1, "%wsrc", "shared" ) + "\tbar.warp.sync -1;\n"
				        + coordinates,
				    "\t@%active fence.proxy.tensormap::generic.acquire.gpu "
				    "[%wslot], 128;\n\t@%active"
				        + load_from( "%wslot", 2, "%k0, %k1" )
				        + await_transactions( "16" ) + fold( "shared", "%bulk", 8 ),
				    []( std::span<const input> launch_inputs, std::size_t thread,
				        bool active ) -> std::uint64_t
				    {
					    return folded( active
					            ? loaded_input( launch_inputs,
					                  column( launch_inputs[ thread ] ),
					                  static_cast<long long>( thread ) )
					            : sentinel_row(),
					        8 );
				    } ) );
				const auto fence_release = "fence.proxy.tensormap::generic.release"
				    + std::string( scope );
				const auto fence_acquire = "fence.proxy.tensormap::generic.acquire"
				    + std::string( scope );
				const auto loaded = []( std::span<const input> launch_inputs,
				                        std::size_t thread, bool ) -> std::uint64_t
				{
					return folded( loaded_input( launch_inputs,
					                   column( launch_inputs[ thread ] ),
					                   static_cast<long long>( thread ) ),
					    8 );
				};
				const auto load = load_from_slot( 2, "%k0, %k1" )
				    + "\tmbarrier.arrive.expect_tx.shared.b64 %state, [%bar], "
				      "16;\n";
				std::ostringstream spin;
				write_spin( spin, "%state", "spin" );
				add_form( result, fence_release, "",
				    fill_destination() + std::string( barrier_setup )
				        + copy_map( 1, "%slotmap", "global" ) + coordinates,
				    "\t@!%active " + fence_release + ";\n"
				        + std::string( acquire_slot ) + load + spin.str()
				        + fold( "shared", "%bulk", 8 ),
				    loaded );
				add_form( result, fence_acquire, "[%slotmap], 128",
				    fill_destination() + std::string( barrier_setup )
				        + copy_map( 1, "%slotmap", "global" )
				        + "\tfence.proxy.tensormap::generic.release.gpu;\n"
				        + coordinates,
				    "\t@!%active " + fence_acquire + " [%slotmap], 128;\n" + load
				        + spin.str() + fold( "shared", "%bulk", 8 ),
				    loaded );
			}
		}

		struct replace_case
		{
			std::string field;
			std::string type;
			std::string operands;
			std::string setup;
			std::size_t map{};
			std::string load;
			std::function<row( std::span<const input>, std::size_t, bool )> expected;
			bool query{};
		};

		// Publish shared maps one per warp iteration with tensormap.cp_fenceproxy.
		// Global slots need only the tensor proxy fences.
		struct replace_space
		{
			std::string_view spelling;
			std::string_view address;
			std::string_view copy_target;
			std::string_view copy_space;
			std::string_view publish;
			// tensormap.query needs a 64-bit address (ptxas rejects 32-bit registers).
			std::string_view query_address;
		};

		const std::string publish_shared = publish_lanes();
		constexpr std::string_view publish_global
		    = "\tfence.proxy.tensormap::generic.release.gpu;\n";
		const std::array<replace_space, 3> replace_spaces{
		    replace_space{ "", "%gsrc", "%bulk_src", "shared", publish_shared, "%gsrc" },
		    replace_space{
		        ".global", "%slotmap", "%slotmap", "global", publish_global, "%slotmap" },
		    replace_space{ ".shared::cta", "%bulk_src", "%bulk_src", "shared",
		        publish_shared, "%src64" } };

		// Inactive lanes still load through the original map.
		std::string replaced_load( std::string_view active, std::string_view inactive,
		    std::string_view active_bytes, std::string_view inactive_bytes )
		{
			std::ostringstream out;
			out << "\t@%active " << active << "\t@!%active " << inactive
			    << "\t@%active mbarrier.arrive.expect_tx.shared.b64 %state, [%bar], "
			    << active_bytes
			    << ";\n\t@!%active mbarrier.arrive.expect_tx.shared.b64 %state, "
			       "[%bar], "
			    << inactive_bytes << ";\n";
			write_spin( out, "%state", "spin" );
			out << fold( "shared", "%bulk", 8 );
			return out.str();
		}

		std::vector<replace_case> replace_cases()
		{
			using inputs = std::span<const input>;
			const std::string two_d = load_from_slot( 2, "%k0, %k1" );
			const std::string coordinates
			    = std::string( column_setup ) + "\tmov.u32 %k1, %index;\n";
			const auto standard = []( inputs launch_inputs, std::size_t thread, bool )
			{
				return loaded_input( launch_inputs,
				    column( launch_inputs[ thread ] ),
				    static_cast<long long>( thread ) );
			};
			std::vector<replace_case> result;
			result.push_back( { ".global_address", ".b64", "%m0",
			    coordinates
			        + "\tmov.u32 %k1, 0;\n\txor.b32 %temp, %index, 1;\n"
			          "\tmul.wide.u32 %m0, %temp, 32;\n\tadd.u64 %m0, %m0, %in_base;\n",
			    1, replaced_load( two_d, two_d, "16", "16" ),
			    []( inputs launch_inputs, std::size_t thread, bool active )
			    {
				    if ( !active )
				    {
					    return loaded_input( launch_inputs,
					        column( launch_inputs[ thread ] ), 0 );
				    }
				    return loaded_input( launch_inputs,
				        column( launch_inputs[ thread ] ),
				        static_cast<long long>( thread ^ 1 ) );
			    } } );
			for ( const std::string_view allocation :
			    { ".alloc_small", ".alloc_large", ".alloc_same" } )
			{
				result.push_back( { ".global_address" + std::string( allocation ),
				    ".b64", "%m0", coordinates + "\tmov.u64 %m0, %in_base;\n", 1,
				    replaced_load( two_d, two_d, "16", "16" ), standard, true } );
			}
			for ( const std::string_view allocation :
			    { ".alloc_small", ".alloc_large" } )
			{
				result.push_back( { std::string( allocation ), "", "", coordinates,
				    1, replaced_load( two_d, two_d, "16", "16" ), standard,
				    true } );
			}
			result.push_back( { ".rank", ".b32", "%e0",
			    std::string( column_setup )
			        + "\tmov.u32 %e0, 1;\n\tand.b32 %k1, %index, 31;\n\tshr.u32 %k2, "
			          "%index, 5;\n",
			    2,
			    replaced_load(
			        two_d, load_from_slot( 3, "%k0, %k1, %k2" ), "16", "16" ),
			    []( inputs launch_inputs, std::size_t thread, bool active )
			    {
				    return loaded_input( launch_inputs,
				        column( launch_inputs[ thread ] ),
				        static_cast<long long>( active ? thread % 32 : thread ) );
			    } } );
			result.push_back(
			    { ".box_dim", ".b32", "0, %e0", coordinates + "\tmov.u32 %e0, 4;\n", 1,
			        replaced_load( two_d, two_d, "32", "16" ),
			        []( inputs launch_inputs, std::size_t thread, bool active )
			        {
				        auto tensor = input_tile();
				        tensor.box[ 0 ] = active ? 4 : 2;
				        const auto memory = input_memory( launch_inputs );
				        return place( sentinel_row(),
				            load_tile( tensor, memory,
				                { column( launch_inputs[ thread ] ),
				                    static_cast<long long>( thread ) } ) );
			        } } );
			// The new row count is the thread's row index or one past it (at least 1: a zero
			// extent faults), so the load reads the row or zero-fills it.
			result.push_back( { ".global_dim", ".b32", "1, %e0",
			    coordinates
			        + "\tcvt.u32.u64 %e0, %raw_c;\n\tshr.u32 %e0, %e0, 1;\n\tand.b32 "
			          "%e0, %e0, 1;\n"
			          "\tadd.u32 %e0, %e0, %index;\n\tmax.u32 %e0, %e0, 1;\n",
			    1, replaced_load( two_d, two_d, "16", "16" ),
			    []( inputs launch_inputs, std::size_t thread, bool active )
			    {
				    auto tensor = input_tile();
				    if ( active )
				    {
					    tensor.extents[ 1 ] = std::max( 1LL,
					        static_cast<long long>( thread
					            + ( ( launch_inputs[ thread ].c >> 1 )
					                & 1 ) ) );
				    }
				    const auto memory = input_memory( launch_inputs );
				    return place( sentinel_row(),
				        load_tile( tensor, memory,
				            { column( launch_inputs[ thread ] ),
				                static_cast<long long>( thread ) } ) );
			    } } );
			result.push_back( { ".global_stride", ".b64", "0, %m0",
			    std::string( column_setup )
			        + "\tshr.u32 %k1, %index, 1;\n\tmov.u64 %m0, 64;\n",
			    1, replaced_load( two_d, two_d, "16", "16" ),
			    []( inputs launch_inputs, std::size_t thread, bool active )
			    {
				    return loaded_input( launch_inputs,
				        column( launch_inputs[ thread ] ),
				        static_cast<long long>(
				            active ? thread / 2 * 2 : thread / 2 ) );
			    } } );
			result.push_back( { ".element_stride", ".b32", "1, %e0",
			    std::string( column_setup )
			        + "\tand.b32 %k1, %index, 30;\n\tshr.u32 %k2, %index, "
			          "5;\n\tmov.u32 %e0, 2;\n"
			          "\ttensormap.replace.tile.box_dim@SPACE@.b1024.b32 [@ADDR@], 1, "
			          "%e0;\n",
			    2,
			    replaced_load( load_from_slot( 3, "%k0, %k1, %k2" ),
			        load_from_slot( 3, "%k0, %k1, %k2" ), "16", "32" ),
			    []( inputs launch_inputs, std::size_t thread, bool active )
			    {
				    auto tensor = input_tile3();
				    tensor.box[ 1 ] = 2;
				    tensor.traversal[ 1 ] = active ? 2 : 1;
				    const auto memory = input_memory( launch_inputs );
				    return place( sentinel_row(),
				        load_tile( tensor, memory,
				            { column( launch_inputs[ thread ] ),
				                static_cast<long long>( thread % 32 & 30 ),
				                static_cast<long long>( thread / 32 ) } ) );
			    } } );
			for ( const std::string_view identity :
			    { ".interleave_layout", ".swizzle_mode", ".swizzle_atomicity" } )
			{
				result.push_back(
				    { std::string( identity ), ".b32", "0", coordinates, 1,
				        replaced_load( two_d, two_d, "16", "16" ), standard } );
			}
			result.push_back( { ".fill_mode", ".b32", "1",
			    "\tcvt.u32.u64 %k0, %raw_c;\n\tshr.u32 %k0, %k0, 2;\n\tand.b32 %k0, "
			    "%k0, 1;\n"
			    "\tshl.b32 %k0, %k0, 3;\n\tmov.u32 %k1, %index;\n",
			    bulk::float_map, replaced_load( two_d, two_d, "16", "16" ),
			    []( inputs launch_inputs, std::size_t thread, bool active )
			    {
				    tile_tensor tensor{ 2, { 8, bulk::rows }, { 4, 32 }, { 4, 1 },
				        { 1, 1, 1, 1, 1 }, 4 };
				    // Out-of-bounds NaN fill measured on sm_120.
				    tensor.fill = active ? 0x7ff77ff7u : 0;
				    const auto memory = input_memory( launch_inputs );
				    return place( sentinel_row(),
				        load_tile( tensor, memory,
				            { 8
				                    * static_cast<long long>(
				                        ( launch_inputs[ thread ].c >> 2 ) & 1 ),
				                static_cast<long long>( thread ) } ) );
			    } } );
			return result;
		}

		std::string replace_instruction(
		    const replace_case& item, const replace_space& space, std::string_view field )
		{
			return "tensormap.replace.tile" + std::string( field )
			    + std::string( space.spelling ) + ".b1024" + item.type;
		}

		void replace_forms( std::vector<form>& result )
		{
			for ( const auto& space : replace_spaces )
			{
				for ( const auto& item : replace_cases() )
				{
					auto extra = item.setup;
					for ( const auto& [ placeholder, text ] :
					    { std::pair{
					          std::string_view( "@SPACE@" ), space.spelling },
					        std::pair{ std::string_view( "@ADDR@" ),
					            space.address } } )
					{
						for ( auto at = extra.find( placeholder );
						    at != std::string::npos;
						    at = extra.find( placeholder ) )
						{
							extra.replace(
							    at, placeholder.size(), text );
						}
					}
					std::string setup = fill_destination()
					    + std::string( barrier_setup )
					    + copy_map(
					        item.map, space.copy_target, space.copy_space )
					    + extra;
					std::string epilogue = std::string( space.publish )
					    + std::string( acquire_slot );
					if ( item.query )
					{
						epilogue += "\ttensormap.query.alloc_class_large"
						    + std::string( space.spelling ) + ".b1024 %q, ["
						    + std::string( space.query_address ) + "];\n";
					}
					epilogue += item.load;
					if ( item.query )
					{
						epilogue
						    += "\tselp.u64 %word, 1, 0, %q;\n\txor.b64 "
						       "%value, %value, %word;\n";
					}
					const bool large
					    = item.field.find( "alloc_large" ) != std::string::npos;
					auto& added = add_form(
					    result, replace_instruction( item, space, item.field ),
					    "[" + std::string( space.address ) + "]"
					        + ( item.operands.empty() ? ""
					                                  : ", " + item.operands ),
					    setup, epilogue,
					    [ expected = item.expected, query = item.query, large ](
					        std::span<const input> launch_inputs,
					        std::size_t thread, bool active ) -> std::uint64_t
					    {
						    auto value = folded(
						        expected( launch_inputs, thread, active ),
						        8 );
						    if ( query && active && large )
						    {
							    value ^= 1;
						    }
						    return value;
					    },
					    120 );
					added.target_variant = 'a';
				}
				// elemtype .u32 -> .s32 turns the scratch map's min reduction signed.
				const reduce_entry unsigned_min{
				    reduction::minimum, "min", 'u', 32 };
				const reduce_entry signed_min{ reduction::minimum, "min", 's', 32 };
				const replace_case elemtype{
				    ".elemtype", ".b32", "3", "", 5, "", {} };
				auto& added = add_form(
				    result, replace_instruction( elemtype, space, ".elemtype" ),
				    "[" + std::string( space.address ) + "], 3",
				    "\tst.shared.u64 [%bulk], %raw_a;\n\tst.shared.u64 [%bulk+8], "
				    "%raw_b;\n"
				    "\tfence.proxy.async.shared::cta;\n"
				        + std::string( tensor_reduce_setup )
				        + copy_map( 5, space.copy_target, space.copy_space )
				        + tensor_coordinates( 1, 5, true ),
				    std::string( space.publish ) + std::string( acquire_slot )
				        + "\tcp.reduce.async.bulk.tensor.1d.global.shared::cta.min."
				          "tile.bulk_group "
				          "[%slotmap, {%k0}], [%bulk];\n"
				        + std::string( await_group ) + fold( "global", "%row", 8 ),
				    [ unsigned_min, signed_min ](
				        std::span<const input> launch_inputs, std::size_t thread,
				        bool active ) -> std::uint64_t
				    {
					    const auto& values = launch_inputs[ thread ];
					    return folded( tensor_row( values, 1,
					                       active ? &signed_min : &unsigned_min,
					                       tensor_reduce_initial( values ) ),
					        8 );
				    },
				    120 );
				added.target_variant = 'a';
			}
		}

		// With ptxas 13.5, predicated tensormap.query writes even on a false guard.
		// Branch around the query instead to preserve the sentinel.
		void dispatch_query( std::ostream& out, const form& probe )
		{
			out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
			       "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n"
			       "\tbra execute;\npositive:\n\t@!%guard bra done;\n\tbra execute;\n"
			       "negative:\n\t@%guard bra done;\nexecute:\n\t"
			    << probe.instruction << '\n';
		}

		void query_forms( std::vector<form>& result )
		{
			for ( const std::string_view space :
			    { ".const", ".param", ".param::entry" } )
			{
				const bool constant = space == ".const";
				const bool indirect = space == ".param::entry";
				const std::string symbol
				    = constant ? constant_tensor_map : "payload";
				auto& item = result.emplace_back(
				    make_form( "tensormap.query.alloc_class_large"
				            + std::string( space ) + ".b1024",
				        make_scalar( 'b', 64 ),
				        "%d, [" + ( indirect ? "%memory" : symbol ) + "]", 1 ) );
				item.target = 120;
				item.target_variant = 'a';
				item.tensor_map = constant ? tensor_map_storage::constant
				                           : tensor_map_storage::parameter;
				item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
				item.body = [ indirect ]( const form& probe, std::ostream& out )
				{
					if ( indirect )
					{
						out << "\tmov.u64 %memory, payload;\n";
					}
					out << "\tmov.pred %d, 1;\n";
					dispatch_query( out, probe );
					write_result( out, probe );
				};
				item.reference
				    = []( const form&, std::span<const input> inputs,
				          std::size_t thread, unsigned mode ) -> std::uint64_t
				{ return !is_active( inputs[ thread ], mode ); };
			}
			for ( const auto& space : replace_spaces )
			{
				for ( const bool large : { false, true } )
				{
					std::string setup = "\tmov.pred %q, 0;\n"
					    + copy_map( 1, space.copy_target, space.copy_space );
					if ( large )
					{
						setup += "\ttensormap.replace.tile.alloc_large"
						    + std::string( space.spelling ) + ".b1024 ["
						    + std::string( space.address ) + "];\n";
					}
					auto& added = add_form(
					    result,
					    "tensormap.query.alloc_class_large"
					        + std::string( space.spelling ) + ".b1024",
					    "%q, [" + std::string( space.query_address ) + "]", "",
					    "",
					    [ large ]( std::span<const input>, std::size_t,
					        bool active ) -> std::uint64_t
					    { return active && large ? 1 : 0; },
					    120 );
					added.target_variant = 'a';
					added.body
					    = [ setup ]( const form& probe, std::ostream& out )
					{
						write_lane_setup( out );
						write_bulk_setup( out );
						out << setup;
						dispatch_query( out, probe );
						out << "done:\n\tselp.u64 %value, 1, 0, %q;\n"
						       "\tst.global.u64 [%out], %value;\n";
					};
				}
			}
		}

		std::string coordinate_list( unsigned count )
		{
			std::string result;
			for ( unsigned index = 0; index < count; ++index )
			{
				result += ( index == 0 ? "%k" : ", %k" ) + std::to_string( index );
			}
			return result;
		}

		row input_box( const input& values, unsigned rank )
		{
			auto target = sentinel_row();
			const auto start = box_start( values, rank, false );
			for ( long long index = 0; index < 2; ++index )
			{
				const auto element = start + index;
				const auto word = element < 0 || element >= 4
				    ? 0
				    : word_at( input_row( values ),
				          static_cast<std::size_t>( element ) );
				set_word( target, static_cast<std::size_t>( index ), word );
			}
			return target;
		}

		// gather4 loads two columns of rows index, index ^ 1, index + 380 and index - 3; rows
		// outside the tensor read as zero.
		void gather_forms( std::vector<form>& result )
		{
			const auto setup = fill_destination() + std::string( barrier_setup )
			    + "\tadd.u64 %map, %block, " + std::to_string( bulk::map_bytes ) + ";\n"
			    + std::string( column_setup )
			    + "\tmov.u32 %k1, %index;\n\txor.b32 %k2, %index, 1;\n"
			      "\tadd.u32 %k3, %index, 380;\n\tsub.u32 %k4, %index, 3;\n";
			const auto gather = []( std::span<const input> launch_inputs,
			                        std::size_t thread, bool active ) -> std::uint64_t
			{
				auto target = sentinel_row();
				if ( !active )
				{
					return folded( target, 8 );
				}
				const auto memory = input_memory( launch_inputs );
				const auto line = static_cast<long long>( thread );
				const std::array<long long, 4> lines{
				    line, line ^ 1, line + 380, line - 3 };
				const auto start = column( launch_inputs[ thread ] );
				for ( std::size_t index = 0; index < lines.size(); ++index )
				{
					const auto bytes = load_tile(
					    input_tile(), memory, { start, lines[ index ] } );
					target = place( target, bytes, 16 * index );
				}
				return folded( target, 8 );
			};
			for ( const auto& hinted : hints )
			{
				add_form( result,
				    "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
				        + std::string( complete_tx )
				        + std::string( hinted.qualifier ),
				    "[%bulk], [%map, {%k0, %k1, %k2, %k3, %k4}], [%bar]"
				        + std::string( hinted.operand ),
				    setup + std::string( hinted.setup ),
				    await_transactions( "64" ) + fold( "shared", "%bulk", 8 ),
				    gather, 100 );
			}
		}

		// An im2col tensor: dimension 0 the channels, 1 to rank - 2 the W/H/D pixel
		// coordinates, rank - 1 the image; bounding box corners per pixel dimension.
		struct im2col_tensor
		{
			unsigned rank{};
			std::array<long long, 5> extents{};
			std::array<int, 3> lower{};
			std::array<int, 3> upper{};
			long long channels{};
			long long pixels{};
			std::size_t element{};
		};

		im2col_tensor im2col_of( const bulk::tensor_map& map )
		{
			im2col_tensor result{ map.rank, {}, map.lower, map.upper, map.channels,
			    map.pixels, bulk::element_bytes( map.type ) };
			for ( unsigned dimension = 0; dimension < map.rank; ++dimension )
			{
				result.extents[ dimension ]
				    = static_cast<long long>( map.extents[ dimension ] );
			}
			return result;
		}

		// PTX ISA 5.5.4 as measured on sm_120: pixels follow the filter base through the
		// bounding box, W fastest, wrapping each pixel dimension to its lower corner and then
		// to the next image; each accessed position is the base plus the im2col offsets.
		// Returns the byte offsets of each pixel's channels in the dense tensor, or -1
		// outside it.
		std::vector<long long> im2col_elements( const im2col_tensor& tensor,
		    std::array<long long, 5> coordinates, std::array<long long, 3> offsets )
		{
			const auto spatial = tensor.rank - 2;
			std::array<long long, 3> base{};
			for ( unsigned dimension = 0; dimension < spatial; ++dimension )
			{
				base[ dimension ] = coordinates[ dimension + 1 ];
			}
			auto image = coordinates[ tensor.rank - 1 ];
			std::vector<long long> result;
			for ( long long pixel = 0; pixel < tensor.pixels; ++pixel )
			{
				bool inside
				    = image >= 0 && image < tensor.extents[ tensor.rank - 1 ];
				long long offset = image;
				for ( auto dimension = static_cast<int>( spatial ) - 1;
				    dimension >= 0; --dimension )
				{
					const auto position
					    = base[ dimension ] + offsets[ dimension ];
					inside = inside && position >= 0
					    && position < tensor.extents[ dimension + 1 ];
					offset
					    = offset * tensor.extents[ dimension + 1 ] + position;
				}
				for ( long long channel = 0; channel < tensor.channels; ++channel )
				{
					const auto index = coordinates[ 0 ] + channel;
					result.push_back( inside && index < tensor.extents[ 0 ]
					        ? ( offset * tensor.extents[ 0 ] + index )
					            * static_cast<long long>( tensor.element )
					        : -1 );
				}
				for ( unsigned dimension = 0; dimension <= spatial; ++dimension )
				{
					if ( dimension == spatial )
					{
						++image;
						break;
					}
					if ( ++base[ dimension ] <= tensor.extents[ dimension + 1 ]
					        - 1 + tensor.upper[ dimension ] )
					{
						break;
					}
					base[ dimension ] = tensor.lower[ dimension ];
				}
			}
			return result;
		}

		// Shift the filter base one pixel left in W but keep H in [0, 0]:
		// a base outside the bounding box traps on sm_120.
		std::string input_im2col_coordinates( unsigned rank )
		{
			std::ostringstream out;
			out << "\tadd.u64 %map, %block, "
			    << ( bulk::input_im2col_first + rank - 3 ) * bulk::map_bytes
			    << ";\n\tcvt.u32.u64 %k0, %raw_c;\n\tshr.u32 %k0, %k0, 3;\n\tand.b32 "
			       "%k0, "
			       "%k0, 1;\n\tshl.b32 %k0, %k0, 1;\n\tshr.u32 %k"
			    << rank - 1 << ", %index, 3;\n";
			switch ( rank )
			{
			case 3:
				out << "\tand.b32 %k1, %index, 7;\n";
				break;
			case 4:
				out << "\tand.b32 %k1, %index, 3;\n\tmov.u32 %k2, 0;\n";
				break;
			default:
				out << "\tand.b32 %k1, %index, 1;\n\tmov.u32 %k2, 0;\n\tshr.u32 "
				       "%k3, %index, 2;\n"
				       "\tand.b32 %k3, %k3, 1;\n";
				break;
			}
			out << "\tsub.s32 %k1, %k1, 1;\n";
			for ( unsigned offset = 0; offset + 2 < rank; ++offset )
			{
				out << "\tshr.b64 %word, %raw_c, " << 8 + offset
				    << ";\n\tcvt.u16.u64 %o" << offset << ", %word;\n\tand.b16 %o"
				    << offset << ", %o" << offset << ", 1;\n";
			}
			return out.str();
		}

		std::array<long long, 5> input_im2col_start(
		    unsigned rank, std::size_t thread, const input& values )
		{
			const auto index = static_cast<long long>( thread );
			std::array<long long, 5> result{
			    2 * static_cast<long long>( ( values.c >> 3 ) & 1 ) };
			result[ rank - 1 ] = index / 8;
			switch ( rank )
			{
			case 3:
				result[ 1 ] = index % 8 - 1;
				break;
			case 4:
				result[ 1 ] = index % 4 - 1;
				break;
			default:
				result[ 1 ] = index % 2 - 1;
				result[ 3 ] = index / 4 % 2;
				break;
			}
			return result;
		}

		std::string offset_list( unsigned count )
		{
			std::string result = "{";
			for ( unsigned index = 0; index < count; ++index )
			{
				result += ( index == 0 ? "%o" : ", %o" ) + std::to_string( index );
			}
			return result + "}";
		}

		// Each input pixel occupies one record of four .u64 channels. Read only the
		// channels selected by the issuing lane, including for remote multicast receivers.
		row input_im2col_box(
		    std::span<const input> launch_inputs, std::size_t issuer, unsigned rank )
		{
			const auto& values = launch_inputs[ issuer ];
			const auto elements = im2col_elements(
			    im2col_of( bulk::tensor_maps[ bulk::input_im2col_first + rank - 3 ] ),
			    input_im2col_start( rank, issuer, values ),
			    { static_cast<long long>( ( values.c >> 8 ) & 1 ),
			        static_cast<long long>( ( values.c >> 9 ) & 1 ),
			        static_cast<long long>( ( values.c >> 10 ) & 1 ) } );
			auto target = sentinel_row();
			for ( std::size_t index = 0; index < elements.size(); ++index )
			{
				const auto offset = static_cast<std::size_t>( elements[ index ] );
				set_word( target, index,
				    elements[ index ] < 0
				        ? 0
				        : word_at( input_row( launch_inputs[ offset / 32 ] ),
				              ( offset % 32 ) / 8 ) );
			}
			return target;
		}

		void tensor_multicast_mode(
		    std::vector<form>& result, unsigned rank, std::string_view mode )
		{
			const bool im2col = mode == ".im2col";
			const auto coordinates = im2col
			    ? input_im2col_coordinates( rank )
			    : tensor_coordinates( rank, rank - 1, false );
			const auto operands = "[%bulk], " + tensor_operand( rank ) + ", [%bar]"
			    + ( im2col ? ", " + offset_list( rank - 2 ) : "" ) + ", %mask";
			for ( const std::string_view width :
			    { ".multicast::cluster", ".multicast::cluster::16b" } )
			{
				for ( const auto& hinted : hints )
				{
					pair_form( add_form( result,
					    "cp.async.bulk.tensor" + dimension( rank )
					        + ".shared::cluster.global" + std::string( mode )
					        + std::string( complete_tx ) + std::string( width )
					        + std::string( hinted.qualifier ),
					    operands + std::string( hinted.operand ),
					    multicast_setup(
					        std::string( hinted.setup ) + coordinates ),
					    multicast_epilogue( im2col ? "32" : "16" ),
					    [ rank, im2col ]( std::span<const input> launch_inputs,
					        std::size_t thread, bool active ) -> std::uint64_t
					    {
						    if ( !active || !receives( thread ) )
						    {
							    return folded( sentinel_row(), 8 );
						    }
						    const auto issuer = thread & ~std::size_t{ 32 };
						    return folded( im2col
						            ? input_im2col_box(
						                  launch_inputs, issuer, rank )
						            : input_box(
						                  launch_inputs[ issuer ], rank ),
						        8 );
					    } ) );
				}
			}
		}

		void tensor_multicast_forms( std::vector<form>& result )
		{
			for ( unsigned rank = 1; rank <= 5; ++rank )
			{
				tensor_multicast_mode( result, rank, "" );
				tensor_multicast_mode( result, rank, ".tile" );
				if ( rank >= 3 )
				{
					tensor_multicast_mode( result, rank, ".im2col" );
				}
			}
		}

		void im2col_load_forms( std::vector<form>& result )
		{
			for ( const std::string_view destination :
			    { ".shared::cluster", ".shared::cta" } )
			{
				for ( unsigned rank = 3; rank <= 5; ++rank )
				{
					for ( const auto& hinted : hints )
					{
						add_form( result,
						    "cp.async.bulk.tensor" + dimension( rank )
						        + std::string( destination )
						        + ".global.im2col"
						        + std::string( complete_tx )
						        + std::string( hinted.qualifier ),
						    "[%bulk], [%map, {" + coordinate_list( rank )
						        + "}], [%bar], " + offset_list( rank - 2 )
						        + std::string( hinted.operand ),
						    fill_destination()
						        + std::string( barrier_setup )
						        + std::string( hinted.setup )
						        + input_im2col_coordinates( rank ),
						    await_transactions( "32" )
						        + fold( "shared", "%bulk", 8 ),
						    [ rank ]( std::span<const input> launch_inputs,
						        std::size_t thread,
						        bool active ) -> std::uint64_t
						    {
							    return folded( active
							            ? input_im2col_box(
							                  launch_inputs, thread,
							                  rank )
							            : sentinel_row(),
							        8 );
						    } );
					}
				}
			}
		}

		// im2col::w (PTX ISA 5.5.5) loads 1 + wHalo pixels starting at w + wOffset.
		// Keep W in bounds or at the zero-filled lower corner (-1). Each pixel has
		// a 64-byte row with 16-byte chunk j at j ^ ((address >> 7) & 3).
		std::string wide_coordinates( unsigned rank )
		{
			std::ostringstream out;
			out << "\tadd.u64 %map, %block, "
			    << ( bulk::input_wide_first + rank - 3 ) * bulk::map_bytes
			    << ";\n\tmov.u32 %k0, 0;\n";
			switch ( rank )
			{
			case 3:
				out << "\trem.u32 %k1, %index, 6;\n\tsub.s32 %k1, %k1, 1;\n";
				break;
			case 4:
				out << "\tand.b32 %k1, %index, 1;\n\tsub.s32 %k1, %k1, 1;\n"
				       "\tshr.u32 %k2, %index, 1;\n\tand.b32 %k2, %k2, 1;\n";
				break;
			default:
				out << "\tmov.u32 %k1, -1;\n\tshr.u32 %k2, %index, 1;\n\tand.b32 "
				       "%k2, %k2, 1;\n"
				       "\tshr.u32 %k3, %index, 2;\n\tand.b32 %k3, %k3, 1;\n";
				break;
			}
			out << "\tshr.u32 %k" << rank - 1 << ", %index, 3;\n"
			    << "\tshr.b64 %word, %raw_c, 8;\n\tcvt.u16.u64 %o0, %word;\n\tand.b16 "
			       "%o0, %o0, 1;\n"
			       "\tshr.b64 %word, %raw_c, 9;\n\tcvt.u16.u64 %o1, %word;\n\tand.b16 "
			       "%o1, %o1, 1;\n"
			       "\tcvt.u32.u16 %e1, %o0;\n\tshl.b32 %e1, %e1, 5;\n\tadd.u32 %e1, "
			       "%e1, 32;\n"
			       "\tmov.b64 %word, "
			    << output_sentinel << ";\n";
			for ( unsigned index = 0; index < 16; ++index )
			{
				out << "\tst.shared.u64 [%bulk+" << 8 * index << "], %word;\n";
			}
			out << "\tfence.proxy.async.shared::cta;\n";
			return out.str();
		}

		std::string unswizzled_fold()
		{
			std::ostringstream out;
			out << "\tshr.u32 %k4, %bulk, 7;\n\tand.b32 %k4, %k4, 3;\n\tmov.u64 "
			       "%value, 0;\n";
			for ( unsigned index = 0; index < 16; ++index )
			{
				const unsigned offset = 8 * ( index % 8 );
				out << "\txor.b32 %k3, %k4, " << offset / 16
				    << ";\n\tshl.b32 %k3, %k3, 4;\n"
				    << "\tadd.u32 %k3, %k3, %bulk;\n\tld.shared.u64 %word, [%k3+"
				    << 64 * ( index / 8 ) + offset % 16 << "];\n";
				if ( index != 0 )
				{
					out << "\tshl.b64 %left, %word, " << index
					    << ";\n\tshr.b64 %right, %word, " << 64 - index
					    << ";\n\tor.b64 %word, %left, %right;\n";
				}
				out << "\txor.b64 %value, %value, %word;\n";
			}
			return out.str();
		}

		void im2col_wide_forms( std::vector<form>& result )
		{
			for ( unsigned rank = 3; rank <= 5; ++rank )
			{
				for ( const auto& hinted : hints )
				{
					add_form(
					    result,
					    "cp.async.bulk.tensor" + dimension( rank )
					        + ".shared::cta.global.im2col::w"
					        + std::string( complete_tx )
					        + std::string( hinted.qualifier ),
					    "[%bulk], [%map, {" + coordinate_list( rank )
					        + "}], [%bar], {%o0, %o1}"
					        + std::string( hinted.operand ),
					    std::string( barrier_setup )
					        + std::string( hinted.setup )
					        + wide_coordinates( rank ),
					    await_transactions( "%e1" ) + unswizzled_fold(),
					    [ rank ]( std::span<const input> launch_inputs,
					        std::size_t thread, bool active ) -> std::uint64_t
					    {
						    std::array<row, 2> rows{
						        sentinel_row(), sentinel_row() };
						    if ( active )
						    {
							    const auto& map = bulk::tensor_maps
							        [ bulk::input_wide_first + rank
							            - 3 ];
							    const auto index
							        = static_cast<long long>( thread );
							    const long long halo
							        = ( launch_inputs[ thread ].c >> 8 )
							        & 1;
							    const long long offset
							        = ( launch_inputs[ thread ].c >> 9 )
							        & 1;
							    const long long w = rank == 3
							        ? index % 6 - 1
							        : rank == 4 ? index % 2 - 1
							                    : -1;
							    std::array<long long, 3> outer{
							        ( index / 2 ) % 2,
							        ( index / 4 ) % 2 };
							    const auto memory
							        = input_memory( launch_inputs );
							    for ( long long pixel = 0;
							        pixel <= halo; ++pixel )
							    {
								    const auto column
								        = w + offset + pixel;
								    std::array<std::uint8_t, 32>
								        bytes{};
								    if ( column >= 0 )
								    {
									    auto linear = index / 8;
									    for ( auto dimension
									        = static_cast<int>(
									              rank )
									            - 2;
									        dimension >= 1;
									        --dimension )
									    {
										    linear = linear
										            * static_cast<
										                long long>(
										                map.extents
										                    [ dimension ] )
										        + ( dimension
										                    == 1
										                ? column
										                : outer[ dimension
										                      - 2 ] );
									    }
									    std::copy_n(
									        memory.begin()
									            + 32 * linear,
									        32, bytes.begin() );
								    }
								    rows[ static_cast<std::size_t>(
								        pixel ) ]
								        = place(
								            sentinel_row(), bytes );
							    }
						    }
						    std::uint64_t value = 0;
						    for ( unsigned word = 0; word < 16; ++word )
						    {
							    value ^= std::rotl(
							        word_at(
							            rows[ word / 8 ], word % 8 ),
							        static_cast<int>( word ) );
						    }
						    return value;
					    },
					    100 );
				}
			}
		}

		void im2col_prefetch_forms( std::vector<form>& result )
		{
			for ( unsigned rank = 3; rank <= 5; ++rank )
			{
				for ( const auto& hinted : hints )
				{
					add_form( result,
					    "cp.async.bulk.prefetch.tensor" + dimension( rank )
					        + ".L2.global.im2col"
					        + std::string( hinted.qualifier ),
					    "[%map, {" + coordinate_list( rank ) + "}], "
					        + offset_list( rank - 2 )
					        + std::string( hinted.operand ),
					    std::string( hinted.setup )
					        + input_im2col_coordinates( rank ),
					    "\tld.global.u64 %value, [%in];\n", record_a );
				}
			}
		}

		std::string scratch_im2col_coordinates( unsigned rank )
		{
			std::ostringstream out;
			out << "\tadd.u64 %map, %block, "
			    << ( bulk::scratch_im2col_first + rank - 3 ) * bulk::map_bytes
			    << ";\n\tmov.u32 %k0, 0;\n\tcvt.u32.u64 %temp, %raw_c;\n\tand.b32 "
			       "%temp, "
			       "%temp, 1;\n\tmov.u32 %k"
			    << rank - 1 << ", %index;\n";
			switch ( rank )
			{
			case 3:
				out << "\tshl.b32 %k1, %temp, 1;\n";
				break;
			case 4:
				out << "\tmov.u32 %k1, 0;\n\tmov.u32 %k2, %temp;\n";
				break;
			default:
				out << "\tmov.u32 %k1, 0;\n\tmov.u32 %k2, 0;\n\tmov.u32 %k3, "
				       "%temp;\n";
				break;
			}
			return out.str();
		}

		void im2col_store_forms( std::vector<form>& result )
		{
			for ( unsigned rank = 3; rank <= 5; ++rank )
			{
				for ( const auto& hinted : hints )
				{
					add_form( result,
					    "cp.async.bulk.tensor" + dimension( rank )
					        + ".global.shared::cta.im2col_no_offs.bulk_group"
					        + std::string( hinted.qualifier ),
					    "[%map, {" + coordinate_list( rank ) + "}], [%bulk_src]"
					        + std::string( hinted.operand ),
					    std::string( fill_source ) + std::string( hinted.setup )
					        + scratch_im2col_coordinates( rank ),
					    std::string( await_group )
					        + fold( "global", "%row", 8 ),
					    []( std::span<const input> launch_inputs,
					        std::size_t thread, bool active ) -> std::uint64_t
					    {
						    const auto& values = launch_inputs[ thread ];
						    if ( !active )
						    {
							    return folded( row{}, 8 );
						    }
						    const auto source = source_row( values );
						    return folded(
						        place( row{},
						            std::span( source ).first( 32 ),
						            32 * ( values.c & 1 ) ),
						        8 );
					    } );
					for ( std::size_t operation = 0;
					    operation < reduction_names.size(); ++operation )
					{
						const auto kind
						    = static_cast<reduction>( operation );
						const bool bitwise = kind == reduction::bitwise_and
						    || kind == reduction::bitwise_or
						    || kind == reduction::bitwise_xor;
						const reduce_entry entry{ kind,
						    reduction_names[ operation ],
						    bitwise ? 'b' : 'u', 32 };
						add_form( result,
						    "cp.reduce.async.bulk.tensor"
						        + dimension( rank ) + ".global.shared::cta."
						        + std::string( entry.name )
						        + ".im2col_no_offs.bulk_group"
						        + std::string( hinted.qualifier ),
						    "[%map, {" + coordinate_list( rank )
						        + "}], [%bulk_src]"
						        + std::string( hinted.operand ),
						    std::string( fill_source )
						        + std::string( hinted.setup )
						        + std::string( tensor_reduce_setup )
						        + scratch_im2col_coordinates( rank ),
						    std::string( await_group )
						        + fold( "global", "%row", 8 ),
						    [ entry ]( std::span<const input> launch_inputs,
						        std::size_t thread,
						        bool active ) -> std::uint64_t
						    {
							    const auto& values
							        = launch_inputs[ thread ];
							    auto target
							        = tensor_reduce_initial( values );
							    if ( active )
							    {
								    reduce_bytes( entry, target,
								        source_row( values ),
								        32 * ( values.c & 1 ), 0,
								        32 );
							    }
							    return folded( target, 8 );
						    } );
					}
				}
			}
		}

		// Doc-derived forms are compiled and opcode-checked, never executed.
		// Store indices: adding another target can reallocate the kernel table.
		// The opcode manifest excludes shared operand setup.
		struct doc_batch
		{
			std::vector<form>& result;
			unsigned target;
			char variant;
			std::size_t index{};
			unsigned count{};

			template <typename... Parts>
			void add( std::string_view spelling, const Parts&... operands )
			{
				if ( count == 0 )
				{
					index = result.size();
					auto& item = result.emplace_back();
					item.spelling = spelling;
					item.type = make_scalar( 'u', 64 );
					item.destination_bits = 64;
					item.target = target;
					item.target_variant = variant;
					item.doc_derived = true;
					item.declarations
					    = "\t.shared .align 128 .b8 bulk_window[384];\n"
					      "\t.reg .b32 %bulk, %bulk_src, %bar, %e0, %k0, %k1, "
					      "%k2, %k3, %k4;\n"
					      "\t.reg .b64 %map, %row, %pol;\n"
					      "\t.reg .b16 %mask, %o0, %o1, %o2;\n";
					item.body = []( const form& probe, std::ostream& out )
					{
						out << "\tmov.u32 %bulk, bulk_window;\n"
						       "\tadd.u32 %bulk_src, %bulk, 128;\n"
						       "\tadd.u32 %bar, %bulk, 256;\n"
						       "\tld.param.u64 %map, [payload];\n"
						       "\tmov.u64 %row, %in;\n"
						       "\tmov.u16 %mask, 3;\n\tmov.u32 %e0, 3;\n"
						       "\tmov.u16 %o0, 1;\n\tmov.u16 %o1, 0;\n"
						       "\tmov.u16 %o2, 0;\n"
						       "\tmov.u32 %k0, 0;\n\tmov.u32 %k1, %index;\n"
						       "\tmov.u32 %k2, 0;\n\tmov.u32 %k3, 0;\n"
						       "\tmov.u32 %k4, 0;\n"
						    << barrier_setup << create_policy << '\t'
						    << probe.instruction << '\n';
					};
				}
				auto& text = result[ index ].instruction;
				if ( count != 0 )
				{
					text += "\n\t";
				}
				text += spelling;
				text += ' ';
				( text.append( operands ), ... );
				text += ';';
				count = ( count + 1 ) % 16;
			}
		};

		constexpr std::array<std::string_view, 7> doc_reports{ "",
		    ".mbarrier::report::disabled",
		    ".mbarrier::report::validity::per_16bytes::80000000",
		    ".mbarrier::report::validity::per_16bytes::8000",
		    ".mbarrier::report::validity::per_16bytes::80",
		    ".mbarrier::report::validity::per_16bytes::8",
		    ".mbarrier::report::validity::per_element::ff" };

		struct doc_multicast
		{
			std::string_view qualifier;
			std::string_view operand;
			bool wide{};
		};

		constexpr std::array doc_multicasts{ doc_multicast{},
		    doc_multicast{ ".multicast::cluster", ", %mask" },
		    doc_multicast{ ".multicast::cluster::16b", ", %mask" },
		    doc_multicast{ ".multicast::cluster::32b", ", %e0", true } };

		// PTX ISA 9.7.10.28.4.1: the global source routes share the reporting
		// mechanism; only the CTA destination allows ignore_oob, and not with validity.
		void doc_copies( std::vector<form>& result, doc_batch& sm107f )
		{
			doc_batch sm90a{ result, 90, 'a' };
			doc_batch sm100f{ result, 100, 'f' };
			for ( const std::string_view semantics : { "", ".weak", ".relaxed.cta",
			          ".relaxed.cluster", ".relaxed.gpu", ".relaxed.sys" } )
			{
				const auto prefix = "cp.async.bulk" + std::string( semantics );
				const auto type
				    = semantics.starts_with( ".relaxed" ) ? ".b128" : "";
				for ( const auto& cache : hints )
				{
					for ( const auto report : doc_reports )
					{
						const auto completion = std::string( complete_tx )
						    + std::string( report );
						if ( !report.empty() || !semantics.empty() )
						{
							auto& batch
							    = report.empty() ? sm90a : sm107f;
							const auto base = prefix
							    + ".shared::cta.global" + completion
							    + std::string( cache.qualifier );
							batch.add( base + type,
							    "[%bulk], [%in], 16, [%bar]",
							    cache.operand );
							if ( report.empty()
							    || report
							        == ".mbarrier::report::disabled" )
							{
								batch.add(
								    base + ".ignore_oob" + type,
								    "[%bulk], [%in], 32, 1, 2, "
								    "[%bar]",
								    cache.operand );
							}
						}
						for ( const auto& multicast : doc_multicasts )
						{
							const bool extended
							    = multicast.wide || !report.empty();
							if ( extended || !semantics.empty() )
							{
								auto& batch
								    = extended ? sm107f : sm90a;
								batch.add( prefix
								        + ".shared::cluster.global"
								        + completion
								        + std::string(
								            multicast.qualifier )
								        + std::string(
								            cache.qualifier )
								        + type,
								    "[%bulk], [%in], 16, [%bar]",
								    multicast.operand,
								    cache.operand );
							}
						}
					}
					if ( !semantics.empty() )
					{
						const auto base = prefix
						    + ".global.shared::cta.bulk_group"
						    + std::string( cache.qualifier );
						sm90a.add( base + type, "[%row], [%bulk_src], 16",
						    cache.operand );
						sm100f.add( base + ".cp_mask" + type,
						    "[%row], [%bulk_src], 16", cache.operand,
						    ", %mask" );
					}
				}
				if ( semantics == ".weak" || semantics == ".relaxed.cta"
				    || semantics == ".relaxed.cluster" )
				{
					sm90a.add( prefix + ".shared::cluster.shared::cta"
					        + std::string( complete_tx ) + type,
					    "[%bulk], [%bulk_src], 16, [%bar]" );
				}
			}
		}

		// Dimension and stride overrides require zero coordinates (PTX ISA 9.7.10.28.5.2).
		struct doc_tensor
		{
			std::string plain;
			std::string address;
			std::string attributes;
			std::string offsets;
			std::string_view attribute_suffix;

			doc_tensor( unsigned rank, std::string_view mode )
			{
				const auto vector = []( unsigned count, std::string_view value )
				{
					std::string text = "{";
					for ( unsigned i = 0; i < count; ++i )
					{
						if ( i != 0 )
						{
							text += ", ";
						}
						text += value;
					}
					return text + "}";
				};
				plain = tensor_operand( rank );
				address = "[%map, %row, ";
				if ( mode == ".tile::gather4" || mode == ".tile::scatter4" )
				{
					plain = "[%map, {%k0, %k1, %k1, %k1, %k1}]";
					address += vector( 5, "%k1" );
				}
				else if ( mode.empty() || mode == ".tile" )
				{
					attributes = address + vector( rank, "%o0" ) + ", ";
					attribute_suffix = ".override::global_dim";
					if ( rank > 1 )
					{
						attributes += vector( rank - 1, "%e0" ) + ", %o1, ";
						attribute_suffix = ".override::global_dim_stride";
					}
					attributes += vector( rank, "0" ) + "]";
					address += vector( rank, "%k0" );
				}
				else
				{
					if ( rank == 3 )
					{
						plain = "[%map, {%k0, %k1, %k1}]";
					}
					address += "{%k0, %k1, %k1";
					for ( unsigned i = 3; i < rank; ++i )
					{
						address += ", %k1";
					}
					address += "}";
					if ( mode == ".im2col" || mode.starts_with( ".im2col::w" ) )
					{
						offsets = ", "
						    + offset_list(
						        mode == ".im2col" ? rank - 2 : 2 );
					}
				}
				address += "]";
			}

			// A null base means the unmodified instruction has a GPU probe.
			template <typename... Parts>
			void emit( doc_batch* base, doc_batch& sm107f, std::string name,
			    std::string_view before, const doc_multicast& multicast,
			    const Parts&... after ) const
			{
				if ( base )
				{
					base->add( name, before, plain, after... );
				}
				name += ".override::global_address";
				sm107f.add( name, before, address, after... );
				if ( !attributes.empty()
				    && ( multicast.qualifier.empty() || multicast.wide ) )
				{
					name += attribute_suffix;
					sm107f.add( name, before, attributes, after... );
				}
			}
		};

		// PTX ISA 9.7.10.28.5.3 and .5.5: prefetch shares load modes, but has
		// eviction priority instead of completion, multicast and CTA group.
		void doc_tensor_loads(
		    doc_batch& sm100a, doc_batch& sm107f, unsigned rank, std::string_view mode )
		{
			const doc_tensor tensor( rank, mode );
			const bool wide = mode == ".tile::gather4" || mode == ".im2col::w";
			const bool wide128 = mode == ".im2col::w::128";
			const auto copy = "cp.async.bulk.tensor" + dimension( rank );
			for ( const bool cluster : { false, true } )
			{
				const auto prefix = copy
				    + ( cluster ? ".shared::cluster.global"
				                : ".shared::cta.global" )
				    + std::string( mode ) + std::string( complete_tx );
				const auto masks
				    = std::span( doc_multicasts )
				          .first( cluster ? doc_multicasts.size() : 1 );
				for ( const auto& multicast : masks )
				{
					for ( const auto report : doc_reports )
					{
						for ( const std::string_view group :
						    { "", ".cta_group::1", ".cta_group::2" } )
						{
							doc_batch* base = nullptr;
							if ( !report.empty() || multicast.wide )
							{
								base = &sm107f;
							}
							else if ( !group.empty() || wide128
							    || ( wide && cluster ) )
							{
								base = &sm100a;
							}
							auto name = prefix;
							name += report;
							name += multicast.qualifier;
							name += group;
							for ( const auto& cache : hints )
							{
								tensor.emit( base, sm107f,
								    name
								        + std::string(
								            cache.qualifier ),
								    "[%bulk], ", multicast,
								    ", [%bar]", tensor.offsets,
								    multicast.operand,
								    cache.operand );
							}
						}
					}
				}
			}
			const auto prefetch = "cp.async.bulk.prefetch.tensor" + dimension( rank )
			    + ".L2.global" + std::string( mode );
			for ( const auto& cache : hints )
			{
				tensor.emit( wide || wide128 ? &sm100a : nullptr, sm107f,
				    prefetch + std::string( cache.qualifier ), "", {},
				    tensor.offsets, cache.operand );
			}
			tensor.emit(
			    &sm107f, sm107f, prefetch + ".L2::evict_last", "", {}, tensor.offsets );
		}

		// PTX ISA 9.7.10.28.5.3–4: scatter4 is copy-only; reductions place
		// redOp before the optional mode. Neither store takes im2col offsets.
		void doc_tensor_stores(
		    doc_batch& sm100a, doc_batch& sm107f, unsigned rank, std::string_view mode )
		{
			const doc_tensor tensor( rank, mode );
			const bool scatter = mode == ".tile::scatter4";
			auto* base = mode == ".im2col_no_offs::w" ? &sm107f : nullptr;
			const auto route = dimension( rank ) + ".global.shared::cta";
			for ( const auto& cache : hints )
			{
				const auto suffix = std::string( mode ) + ".bulk_group"
				    + std::string( cache.qualifier );
				tensor.emit( scatter ? &sm100a : base, sm107f,
				    "cp.async.bulk.tensor" + route + suffix, "", {},
				    ", [%bulk_src]", cache.operand );
				if ( !scatter )
				{
					for ( const auto op : reduction_names )
					{
						tensor.emit( base, sm107f,
						    "cp.reduce.async.bulk.tensor" + route + "."
						        + std::string( op ) + suffix,
						    "", {}, ", [%bulk_src]", cache.operand );
					}
				}
			}
		}

		void doc_derived_forms( std::vector<form>& result )
		{
			doc_batch sm100a{ result, 100, 'a' };
			doc_batch sm107f{ result, 107, 'f' };
			doc_copies( result, sm107f );
			for ( unsigned rank = 1; rank <= 5; ++rank )
			{
				for ( const auto mode : { "", ".tile" } )
				{
					doc_tensor_loads( sm100a, sm107f, rank, mode );
					doc_tensor_stores( sm100a, sm107f, rank, mode );
				}
				if ( rank == 2 )
				{
					doc_tensor_loads( sm100a, sm107f, rank, ".tile::gather4" );
					doc_tensor_stores(
					    sm100a, sm107f, rank, ".tile::scatter4" );
				}
				if ( rank >= 3 )
				{
					for ( const auto mode :
					    { ".im2col", ".im2col::w", ".im2col::w::128" } )
					{
						doc_tensor_loads( sm100a, sm107f, rank, mode );
					}
					for ( const auto mode :
					    { ".im2col_no_offs", ".im2col_no_offs::w" } )
					{
						doc_tensor_stores( sm100a, sm107f, rank, mode );
					}
				}
			}

			// Additional operand cases: 8-bit sizes with mixed register/literal zeros,
			// and 96B swizzling (PTX ISA 9.7.10.29, sm_103a/sm_107a).
			auto& sizes = result.emplace_back( make_form(
			    "cp.async.bulk.prefetch.tensor.2d.L2.global.override::global_address"
			    ".override::global_dim_stride",
			    make_scalar( 'u', 64 ),
			    "[%map, %row, {%dim8, %dim8}, {%e0}, %o1, {%zero, 0}]" ) );
			sizes.doc_derived = true;
			sizes.target = 107;
			sizes.target_variant = 'f';
			sizes.declarations = "\t.reg .b8 %dim8;\n\t.reg .b32 %zero, %e0;\n"
			                     "\t.reg .b16 %o1;\n\t.reg .b64 %map, %row;\n";
			sizes.body = []( const form& probe, std::ostream& out )
			{
				out << "\tld.param.u64 %map, [payload];\n\tmov.u64 %row, %in;\n"
				       "\tmov.u32 %e0, 3;\n\tcvt.u8.u32 %dim8, %e0;\n"
				       "\tmov.u16 %o1, 0;\n\tmov.u32 %zero, 0;\n\t"
				    << probe.instruction << '\n';
			};
			auto& swizzle = result.emplace_back(
			    make_form( "tensormap.replace.tile.swizzle_mode.shared::cta.b1024.b32",
			        make_scalar( 'u', 64 ), "[%bulk_src], 4" ) );
			swizzle.doc_derived = true;
			swizzle.target = 103;
			swizzle.target_variant = 'a';
			swizzle.declarations = "\t.shared .align 128 .b8 bulk_window[128];\n"
			                       "\t.reg .b32 %bulk_src;\n";
			swizzle.body = []( const form& probe, std::ostream& out )
			{
				out << "\tmov.u32 %bulk_src, bulk_window;\n\t" << probe.instruction
				    << '\n';
			};
		}
	}

	std::vector<form> bulk_forms()
	{
		std::vector<form> result;
		copy_in_forms( result );
		copy_out_forms( result );
		reduce_forms( result );
		prefetch_forms( result );
		group_forms( result );
		fence_forms( result );
		tensor_load_forms( result );
		tensor_store_forms( result );
		tensor_reduce_forms( result );
		tensor_prefetch_forms( result );
		store_forms( result );
		cluster_copy_forms( result );
		cluster_reduce_forms( result );
		multicast_forms( result );
		ignore_forms( result );
		restricted_wait_forms( result );
		tensormap_fence_forms( result );
		replace_forms( result );
		query_forms( result );
		tensor_multicast_forms( result );
		gather_forms( result );
		im2col_load_forms( result );
		im2col_wide_forms( result );
		im2col_prefetch_forms( result );
		im2col_store_forms( result );
		doc_derived_forms( result );
		return result;
	}
}
