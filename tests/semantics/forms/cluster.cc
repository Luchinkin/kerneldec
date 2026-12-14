#include "families.hh"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		using cluster_shape = std::array<unsigned, 3>;
		using slot = std::array<std::uint8_t, 32>;

		constexpr cluster_shape cluster_1{ 1, 1, 1 };
		constexpr cluster_shape cluster_2{ 2, 1, 1 };
		constexpr cluster_shape cluster_4{ 2, 1, 2 };
		constexpr cluster_shape no_cluster{};
		constexpr std::uint64_t combine_factor = 1099511628211ull;

		// Probe CTAs are 8x2x2 threads in a 2x3x2 grid: thread / 32 is the linear CTA index.
		std::array<unsigned, 3> coordinates( std::size_t block )
		{
			return { static_cast<unsigned>( block % 2 ),
			    static_cast<unsigned>( block / 2 % 3 ),
			    static_cast<unsigned>( block / 6 ) };
		}

		unsigned rank_count( const cluster_shape& cluster )
		{
			return cluster[ 0 ] * cluster[ 1 ] * cluster[ 2 ];
		}

		// %cluster_ctarank counts x fastest, then y, then z.
		unsigned rank_of( const cluster_shape& cluster, std::size_t thread )
		{
			const auto at = coordinates( thread / 32 );
			return at[ 0 ] % cluster[ 0 ]
			    + cluster[ 0 ]
			    * ( at[ 1 ] % cluster[ 1 ]
			        + cluster[ 1 ] * ( at[ 2 ] % cluster[ 2 ] ) );
		}

		// The thread with the same lane in the CTA of `rank` in the thread's cluster.
		std::size_t peer( const cluster_shape& cluster, std::size_t thread, unsigned rank )
		{
			const auto at = coordinates( thread / 32 );
			const std::array<unsigned, 3> offset{ rank % cluster[ 0 ],
			    rank / cluster[ 0 ] % cluster[ 1 ],
			    rank / ( cluster[ 0 ] * cluster[ 1 ] ) };
			std::array<unsigned, 3> block{};
			for ( std::size_t axis = 0; axis < 3; ++axis )
			{
				block[ axis ]
				    = at[ axis ] - at[ axis ] % cluster[ axis ] + offset[ axis ];
			}
			return ( block[ 0 ] + 2 * block[ 1 ] + 6 * block[ 2 ] ) * 32 + thread % 32;
		}

		unsigned target_rank( const cluster_shape& cluster, std::size_t thread )
		{
			return ( rank_of( cluster, thread ) + 1 ) % rank_count( cluster );
		}

		std::size_t target_of( const cluster_shape& cluster, std::size_t thread )
		{
			return peer( cluster, thread, target_rank( cluster, thread ) );
		}

		// The thread whose target is `thread`.
		std::size_t source_of( const cluster_shape& cluster, std::size_t thread )
		{
			const auto count = rank_count( cluster );
			return peer(
			    cluster, thread, ( rank_of( cluster, thread ) + count - 1 ) % count );
		}

		// Each thread's 32-byte shared slot holds its a, b, c and guard words.
		slot slot_of( const input& values )
		{
			slot result{};
			const std::array words{ values.a, values.b, values.c, values.guard };
			for ( std::size_t word = 0; word < words.size(); ++word )
			{
				for ( std::size_t byte = 0; byte < 8; ++byte )
				{
					result[ word * 8 + byte ] = static_cast<std::uint8_t>(
					    words[ word ] >> ( 8 * byte ) );
				}
			}
			return result;
		}

		std::uint64_t read( const slot& bytes, std::size_t offset, unsigned bits )
		{
			std::uint64_t value = 0;
			for ( std::size_t byte = 0; byte < bits / 8; ++byte )
			{
				value |= std::uint64_t{ bytes[ offset + byte ] } << ( 8 * byte );
			}
			return value;
		}

		void write( slot& bytes, std::size_t offset, unsigned bits, std::uint64_t value )
		{
			for ( std::size_t byte = 0; byte < bits / 8; ++byte )
			{
				bytes[ offset + byte ]
				    = static_cast<std::uint8_t>( value >> ( 8 * byte ) );
			}
		}

		std::uint64_t mix( std::uint64_t value )
		{
			value += 0x9e3779b97f4a7c15ull;
			value = ( value ^ ( value >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
			value = ( value ^ ( value >> 27 ) ) * 0x94d049bb133111ebull;
			return value ^ ( value >> 31 );
		}

		std::vector<input> thread_inputs( std::uint64_t salt )
		{
			std::vector<input> result( thread_count );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				const auto base = salt * 0x10000 + thread * 4;
				result[ thread ] = { mix( base ), mix( base + 1 ), mix( base + 2 ),
				    mix( base + 3 ) >> 63 };
			}
			return result;
		}

		// All threads in a cluster must agree on whether to execute the instruction.
		std::vector<input> uniform_inputs(
		    std::uint64_t salt, const cluster_shape& cluster )
		{
			auto result = thread_inputs( salt );
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				const auto at = coordinates( thread / 32 );
				const auto x = at[ 0 ] / cluster[ 0 ];
				const auto y = at[ 1 ] / cluster[ 1 ];
				const auto z = at[ 2 ] / cluster[ 2 ];
				result[ thread ].guard
				    = ( x + 2 / cluster[ 0 ] * ( y + 3 / cluster[ 1 ] * z ) ) % 2;
			}
			return result;
		}

		std::string register_name( unsigned bits, unsigned index )
		{
			return ( bits <= 16         ? "%h"
			               : bits == 32 ? "%e"
			                            : "%w" )
			    + std::to_string( index );
		}

		unsigned register_bits( unsigned bits )
		{
			return bits <= 16 ? 16 : bits;
		}

		std::uint64_t fill( unsigned bits )
		{
			return output_sentinel & mask( register_bits( bits ) );
		}

		std::string widen( unsigned bits, std::string_view source )
		{
			if ( bits == 64 )
			{
				return "\tmov.b64 %value, " + std::string( source ) + ";\n";
			}
			return "\tcvt.u64.u" + std::to_string( bits ) + " %value, "
			    + std::string( source ) + ";\n";
		}

		constexpr std::string_view declarations
		    = "\t.shared .align 16 .b8 cells[1024];\n"
		      "\t.reg .b16 %h<4>;\n"
		      "\t.reg .b32 %e<4>;\n"
		      "\t.reg .b64 %w<4>;\n"
		      "\t.reg .b32 %lane, %slot, %rank, %count, %target, %remote;\n"
		      "\t.reg .b64 %slot64, %remote64, %shared_generic, %remote_generic;\n"
		      "\t.reg .pred %active, %step, %inactive, %flag;\n";

		constexpr std::string_view slot_prologue
		    = "\tmov.u32 %lane, %tid.z;\n"
		      "\tmov.u32 %temp, %tid.y;\n"
		      "\tmad.lo.u32 %lane, %lane, 2, %temp;\n"
		      "\tmov.u32 %temp, %tid.x;\n"
		      "\tmad.lo.u32 %lane, %lane, 8, %temp;\n"
		      "\tmov.u32 %slot, cells;\n"
		      "\tmad.lo.u32 %slot, %lane, 32, %slot;\n"
		      "\tst.shared.u64 [%slot], %raw_a;\n"
		      "\tst.shared.u64 [%slot+8], %raw_b;\n"
		      "\tst.shared.u64 [%slot+16], %raw_c;\n"
		      "\tst.shared.u64 [%slot+24], %raw_guard;\n"
		      "\tmov.b16 %h0, 19440;\n"
		      "\tmov.b16 %h1, 19440;\n"
		      "\tmov.b16 %h2, 19440;\n"
		      "\tmov.b16 %h3, 19440;\n"
		      "\tmov.b32 %e0, 2261928944;\n"
		      "\tmov.b32 %e1, 2261928944;\n"
		      "\tmov.b32 %e2, 2261928944;\n"
		      "\tmov.b32 %e3, 2261928944;\n"
		      "\tmov.b64 %w0, 11944564847147109360;\n"
		      "\tmov.b64 %w1, 11944564847147109360;\n"
		      "\tmov.b64 %w2, 11944564847147109360;\n"
		      "\tmov.b64 %w3, 11944564847147109360;\n"
		      "\tsetp.eq.u32 %active, %mode, 0;\n"
		      "\tsetp.eq.u32 %step, %mode, 1;\n"
		      "\tand.pred %step, %step, %guard;\n"
		      "\tor.pred %active, %active, %step;\n"
		      "\tsetp.eq.u32 %step, %mode, 2;\n"
		      "\tnot.pred %inactive, %guard;\n"
		      "\tand.pred %step, %step, %inactive;\n"
		      "\tor.pred %active, %active, %step;\n";

		// Each thread addresses the slot of its lane in the CTA of the next cluster rank.
		constexpr std::string_view cluster_prologue
		    = "\tmov.u32 %rank, %cluster_ctarank;\n"
		      "\tmov.u32 %count, %cluster_nctarank;\n"
		      "\tadd.u32 %target, %rank, 1;\n"
		      "\trem.u32 %target, %target, %count;\n"
		      "\tmapa.shared::cluster.u32 %remote, %slot, %target;\n"
		      "\tcvt.u64.u32 %slot64, %slot;\n"
		      "\tcvt.u64.u32 %remote64, %remote;\n"
		      "\tcvta.shared.u64 %shared_generic, %slot64;\n"
		      "\tmapa.u64 %remote_generic, %shared_generic, %target;\n";

		constexpr std::string_view synchronize
		    = "\tbarrier.cluster.arrive;\n\tbarrier.cluster.wait;\n";

		// Cluster barriers ensure remote slots are initialized and stay alive.
		// If `after` reads remote memory it must run before the final barrier.
		form& add_probe( std::vector<form>& result, std::string spelling,
		    std::string_view operands, cluster_shape cluster, bool exchange,
		    std::string before, std::string after, std::vector<input> inputs,
		    reference_function reference, bool reads_remote = false )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), make_scalar( 'u', 64 ), operands ) );
			item.target = 90;
			item.cluster = cluster;
			item.declarations = declarations;
			item.boundaries = std::move( inputs );
			item.reference = std::move( reference );
			item.body = [ exchange, reads_remote, before = std::move( before ),
			                after = std::move( after ) ](
			                const form& probe, std::ostream& out )
			{
				out << slot_prologue;
				if ( exchange )
				{
					out << cluster_prologue << synchronize;
				}
				out << before;
				write_dispatch( out, probe.instruction );
				out << "done:\n";
				if ( reads_remote )
				{
					out << after;
				}
				if ( exchange )
				{
					out << synchronize;
				}
				if ( !reads_remote )
				{
					out << after;
				}
				out << "\tst.global.u64 [%out], %value;\n";
			};
			return item;
		}

		std::string type_suffix( const scalar& type )
		{
			return "." + type.name;
		}

		const std::array<scalar, 14>& access_types()
		{
			static const std::array types{ make_scalar( 'b', 8 ),
			    make_scalar( 'b', 16 ), make_scalar( 'b', 32 ), make_scalar( 'b', 64 ),
			    make_scalar( 'u', 8 ), make_scalar( 'u', 16 ), make_scalar( 'u', 32 ),
			    make_scalar( 'u', 64 ), make_scalar( 's', 8 ), make_scalar( 's', 16 ),
			    make_scalar( 's', 32 ), make_scalar( 's', 64 ), make_scalar( 'f', 32 ),
			    make_scalar( 'f', 64 ) };
			return types;
		}

		// A load destination is 32 bits wide unless the type is 64-bit, so narrow loads show
		// their extension.
		unsigned load_bits( const scalar& type )
		{
			return type.bits == 64 ? 64 : 32;
		}

		std::uint64_t loaded( const slot& bytes, std::size_t offset, const scalar& type,
		    unsigned destination_bits )
		{
			return extend( read( bytes, offset, type.bits ), type.bits, type.is_signed )
			    & mask( destination_bits );
		}

		void add_remote_load( std::vector<form>& result, std::string_view prefix,
		    const scalar& type, unsigned count, cluster_shape cluster,
		    std::string_view address = "%remote", unsigned destination_bits = 0,
		    std::size_t offset = 0 )
		{
			const auto bits = destination_bits != 0 ? destination_bits
			    : count == 1                        ? load_bits( type )
			                                        : register_bits( type.bits );
			std::string destinations;
			std::string after;
			for ( unsigned element = 0; element < count; ++element )
			{
				const auto name = register_name( bits, element );
				destinations += ( element == 0 ? "" : ", " ) + name;
				if ( element == 0 )
				{
					after += widen( bits, name );
				}
				else
				{
					after += bits == 64 ? "\tmov.b64 %w3, " + name + ";\n"
					                    : "\tcvt.u64.u" + std::to_string( bits )
					        + " %w3, " + name + ";\n";
					after += "\tmad.lo.u64 %value, %value, "
					    + std::to_string( combine_factor ) + ", %w3;\n";
				}
			}
			if ( count > 1 )
			{
				destinations = "{" + destinations + "}";
			}
			const auto vector
			    = count == 1 ? std::string() : ".v" + std::to_string( count );
			add_probe( result, std::string( prefix ) + vector + type_suffix( type ),
			    destinations + ", [" + std::string( address ) + "]", cluster, true, {},
			    after, thread_inputs( result.size() ),
			    [ cluster, type, count, bits, offset ]( const form&,
			        std::span<const input> inputs, std::size_t thread,
			        unsigned mode ) -> std::uint64_t
			    {
				    const bool active = is_active( inputs[ thread ], mode );
				    const auto bytes
				        = slot_of( inputs[ target_of( cluster, thread ) ] );
				    std::uint64_t value = 0;
				    for ( unsigned element = 0; element < count; ++element )
				    {
					    const auto item = active
					        ? loaded( bytes, offset + element * type.bits / 8,
					              type, bits )
					        : fill( bits );
					    value = element == 0 ? item
					                         : value * combine_factor + item;
				    }
				    return value;
			    } );
		}

		// The element stored by a store probe: 16-bit steps of b, or b and c for 64 bits.
		std::uint64_t stored_element( const input& values, unsigned bits, unsigned element )
		{
			if ( bits == 64 )
			{
				return element == 0 ? values.b : values.c;
			}
			return ( values.b >> ( 16 * element ) ) & mask( bits );
		}

		std::string store_operands( unsigned bits, unsigned count )
		{
			std::string text;
			for ( unsigned element = 0; element < count; ++element )
			{
				const auto name = register_name( bits, element );
				if ( bits == 64 )
				{
					text += "\tmov.b64 " + name + ", "
					    + ( element == 0 ? "%raw_b" : "%raw_c" ) + ";\n";
				}
				else
				{
					text += "\tshr.b64 %w3, %raw_b, "
					    + std::to_string( 16 * element ) + ";\n\tcvt.u"
					    + std::to_string( register_bits( bits ) ) + ".u64 "
					    + name + ", %w3;\n";
				}
			}
			return text;
		}

		constexpr std::string_view read_slot
		    = "\tld.shared.u64 %value, [%slot];\n\tld.shared.u64 %w3, [%slot+8];\n"
		      "\tmad.lo.u64 %value, %value, 1099511628211, %w3;\n";

		std::uint64_t slot_result( const slot& bytes )
		{
			return read( bytes, 0, 64 ) * combine_factor + read( bytes, 8, 64 );
		}

		// st to the next rank's slot; the result is the thread's own slot, written by the
		// previous rank.
		void add_remote_store( std::vector<form>& result, std::string_view prefix,
		    const scalar& type, unsigned count, cluster_shape cluster,
		    std::string_view address = "%remote" )
		{
			std::string sources;
			for ( unsigned element = 0; element < count; ++element )
			{
				sources += ( element == 0 ? "" : ", " )
				    + register_name( type.bits, element );
			}
			if ( count > 1 )
			{
				sources = "{" + sources + "}";
			}
			const auto vector
			    = count == 1 ? std::string() : ".v" + std::to_string( count );
			add_probe( result, std::string( prefix ) + vector + type_suffix( type ),
			    "[" + std::string( address ) + "], " + sources, cluster, true,
			    store_operands( type.bits, count ), std::string( read_slot ),
			    thread_inputs( result.size() ),
			    [ cluster, type, count ]( const form&, std::span<const input> inputs,
			        std::size_t thread, unsigned mode ) -> std::uint64_t
			    {
				    auto bytes = slot_of( inputs[ thread ] );
				    const auto& source = inputs[ source_of( cluster, thread ) ];
				    if ( is_active( source, mode ) )
				    {
					    for ( unsigned element = 0; element < count; ++element )
					    {
						    write( bytes, element * type.bits / 8,
						        type.bits,
						        stored_element(
						            source, type.bits, element ) );
					    }
				    }
				    return slot_result( bytes );
			    } );
		}

		enum class atomic_kind
		{
			bitwise_and,
			bitwise_or,
			bitwise_xor,
			exchange,
			compare_exchange,
			add,
			increment,
			decrement,
			minimum,
			maximum,
		};

		constexpr std::string_view atomic_names[]{
		    "and", "or", "xor", "exch", "cas", "add", "inc", "dec", "min", "max" };

		bool is_half( const scalar& type )
		{
			return type.name == "f16" || type.name == "bf16" || type.name == "f16x2"
			    || type.name == "bf16x2";
		}

		// Half-precision lanes of the probes hold integers below 256 in magnitude, whose
		// sums f16 and bf16 represent exactly; rounding is probed by the atomic forms.
		std::uint64_t integer_half( int value, bool brain )
		{
			if ( value == 0 )
			{
				return 0;
			}
			const std::uint64_t sign = value < 0 ? 0x8000 : 0;
			const auto magnitude = static_cast<unsigned>( value < 0 ? -value : value );
			const int exponent = std::bit_width( magnitude ) - 1;
			const int fraction = brain ? 7 : 10;
			const std::uint64_t bias = brain ? 127 : 15;
			return sign
			    | ( ( static_cast<std::uint64_t>( exponent ) + bias ) << fraction )
			    | ( ( std::uint64_t{ magnitude } << ( fraction - exponent ) )
			        & mask( static_cast<unsigned>( fraction ) ) );
		}

		int half_integer( std::uint64_t bits, bool brain )
		{
			if ( ( bits & 0x7fff ) == 0 )
			{
				return 0;
			}
			const int fraction = brain ? 7 : 10;
			const int exponent = static_cast<int>( ( bits & 0x7fff ) >> fraction )
			    - ( brain ? 127 : 15 );
			const auto significand
			    = ( bits & mask( static_cast<unsigned>( fraction ) ) )
			    | ( std::uint64_t{ 1 } << fraction );
			const auto magnitude
			    = static_cast<int>( significand >> ( fraction - exponent ) );
			return ( bits & 0x8000 ) != 0 ? -magnitude : magnitude;
		}

		std::uint64_t add_halves( const scalar& type, std::uint64_t old, std::uint64_t b )
		{
			const bool brain = type.name.starts_with( "bf" );
			std::uint64_t result = 0;
			for ( unsigned lane = 0; lane < type.bits; lane += 16 )
			{
				result
				    |= integer_half( half_integer( ( old >> lane ) & 0xffff, brain )
				               + half_integer( ( b >> lane ) & 0xffff, brain ),
				           brain )
				    << lane;
			}
			return result;
		}

		// PTX ISA 9.7.13.5 on `bits`-wide operands; float add rounds to nearest even.
		std::uint64_t apply( atomic_kind kind, const scalar& type, std::uint64_t old,
		    std::uint64_t b, std::uint64_t c )
		{
			const auto bits = type.bits;
			old &= mask( bits );
			b &= mask( bits );
			c &= mask( bits );
			const auto signed_value = []( std::uint64_t value, unsigned width )
			{ return static_cast<std::int64_t>( extend( value, width, true ) ); };
			switch ( kind )
			{
			case atomic_kind::bitwise_and:
				return old & b;
			case atomic_kind::bitwise_or:
				return old | b;
			case atomic_kind::bitwise_xor:
				return old ^ b;
			case atomic_kind::exchange:
				return b;
			case atomic_kind::compare_exchange:
				return old == b ? c : old;
			case atomic_kind::add:
				if ( is_half( type ) )
				{
					return add_halves( type, old, b );
				}
				if ( type.name == "f32" )
				{
					return std::bit_cast<std::uint32_t>(
					    std::bit_cast<float>(
					        static_cast<std::uint32_t>( old ) )
					    + std::bit_cast<float>(
					        static_cast<std::uint32_t>( b ) ) );
				}
				if ( type.name == "f64" )
				{
					return std::bit_cast<std::uint64_t>(
					    std::bit_cast<double>( old )
					    + std::bit_cast<double>( b ) );
				}
				return ( old + b ) & mask( bits );
			case atomic_kind::increment:
				return old >= b ? 0 : old + 1;
			case atomic_kind::decrement:
				return old == 0 || old > b ? b : old - 1;
			case atomic_kind::minimum:
			case atomic_kind::maximum:
			{
				const bool less = type.is_signed
				    ? signed_value( old, bits ) < signed_value( b, bits )
				    : old < b;
				return ( kind == atomic_kind::minimum ) == less ? old : b;
			}
			}
			std::unreachable();
		}

		// Operands that exercise each operation: equal compare values on even lanes, small
		// counters, normal floats (subnormals on odd lanes for `.noftz`), and small integers
		// in half-precision lanes.
		std::vector<input> atomic_inputs( std::uint64_t salt, atomic_kind kind,
		    const scalar& type, cluster_shape cluster, bool no_flush )
		{
			auto result = thread_inputs( salt );
			const auto normal = [ &type ]( std::uint64_t value )
			{
				if ( type.bits == 32 )
				{
					return ( value & 0x807fffffull )
					    | ( ( 110 + value % 40 ) << 23 );
				}
				return ( value & 0x800fffffffffffffull )
				    | ( ( 1000 + value % 40 ) << 52 );
			};
			const auto halves = [ &type ]( std::uint64_t value )
			{
				const bool brain = type.name.starts_with( "bf" );
				std::uint64_t bits = 0;
				for ( unsigned lane = 0; lane < type.bits; lane += 16 )
				{
					bits |= integer_half( static_cast<int>(
					                          ( value >> ( lane + 3 ) ) % 128 )
					                - 64,
					            brain )
					    << lane;
				}
				return bits;
			};
			for ( std::size_t thread = 0; thread < thread_count; ++thread )
			{
				auto& values = result[ thread ];
				if ( is_half( type ) )
				{
					values.a = halves( values.a );
					values.b = halves( values.b );
				}
				else if ( no_flush && thread % 2 == 1 )
				{
					values.a &= 0x807fffffull;
					values.b &= 0x807fffffull;
				}
				else if ( type.name == "f32" || type.name == "f64" )
				{
					values.a = normal( values.a );
					values.b = normal( values.b );
				}
				if ( ( kind == atomic_kind::increment
				         || kind == atomic_kind::decrement )
				    && thread % 2 == 0 )
				{
					values.a %= 6;
					values.b %= 6;
				}
			}
			if ( kind == atomic_kind::compare_exchange )
			{
				for ( std::size_t thread = 0; thread < thread_count; thread += 2 )
				{
					result[ thread ].b
					    = result[ target_of( cluster, thread ) ].a;
				}
			}
			return result;
		}

		// Combine the next rank's old value with our slot as updated by the previous rank.
		// Load packed halves directly: ptxas 13.5 on sm_120 can drop the high half
		// of a shared atomic operand produced by cvt.u32.u64.
		void add_remote_atomic( std::vector<form>& result, std::string_view prefix,
		    atomic_kind kind, const scalar& type, cluster_shape cluster, bool reduction,
		    bool no_flush = false, bool sink = false )
		{
			const auto spelling = std::string( prefix ) + "."
			    + std::string( atomic_names[ std::to_underlying( kind ) ] )
			    + ( no_flush ? ".noftz" : "" ) + type_suffix( type );
			const auto bits = type.bits;
			const auto operand_bits = register_bits( bits );
			const auto widen_operand = [ & ]( std::string_view raw, unsigned index )
			{
				const auto name = register_name( bits, index );
				return bits == 64
				    ? "\tmov.b64 " + name + ", " + std::string( raw ) + ";\n"
				    : "\tcvt.u" + std::to_string( operand_bits ) + ".u64 " + name
				        + ", " + std::string( raw ) + ";\n";
			};
			auto before = is_half( type ) && bits == 32
			    ? "\tld.global.u32 " + register_name( bits, 1 ) + ", [%in+8];\n"
			    : widen_operand( "%raw_b", 1 );
			before += widen_operand( "%raw_c", 2 );
			std::string operands = "[%remote], " + register_name( bits, 1 );
			if ( kind == atomic_kind::compare_exchange )
			{
				operands += ", " + register_name( bits, 2 );
			}
			std::string after = "\tld.shared.u64 %w3, [%slot];\n";
			if ( sink )
			{
				operands = "_, " + operands;
			}
			if ( reduction || sink )
			{
				after += "\tmov.b64 %value, %w3;\n";
			}
			else
			{
				operands = register_name( bits, 0 ) + ", " + operands;
				after += widen( operand_bits, register_name( bits, 0 ) )
				    + "\tmad.lo.u64 %value, %value, 1099511628211, %w3;\n";
			}
			add_probe( result, spelling, operands, cluster, true, std::move( before ),
			    std::move( after ),
			    atomic_inputs( result.size(), kind, type, cluster, no_flush ),
			    [ cluster, kind, type, memory_only = reduction || sink ]( const form&,
			        std::span<const input> inputs, std::size_t thread,
			        unsigned mode ) -> std::uint64_t
			    {
				    auto bytes = slot_of( inputs[ thread ] );
				    const auto& source = inputs[ source_of( cluster, thread ) ];
				    if ( is_active( source, mode ) )
				    {
					    write( bytes, 0, type.bits,
					        apply( kind, type, read( bytes, 0, type.bits ),
					            source.b, source.c ) );
				    }
				    const auto memory = read( bytes, 0, 64 );
				    if ( memory_only )
				    {
					    return memory;
				    }
				    const auto old = is_active( inputs[ thread ], mode )
				        ? inputs[ target_of( cluster, thread ) ].a
				            & mask( type.bits )
				        : fill( type.bits );
				    return old * combine_factor + memory;
			    } );
		}

		// Swap our (a,b) into the next rank's aligned slot. Sample the comparand
		// before any rank writes; c can flip a bit in either half independently.
		void add_wide_remote_atomic( std::vector<form>& result, const std::string& prefix,
		    bool exchange, bool returning )
		{
			std::string before = "\tmov.b128 %replacement, {%raw_a, %raw_b};\n";
			if ( !exchange )
			{
				before += "\tld.shared::cluster.v2.u64 {%w0, %w1}, [%remote];\n"
				          "\tand.b64 %w2, %raw_c, 1;\n"
				          "\tand.b64 %w3, %raw_c, 2;\n"
				          "\txor.b64 %w0, %w0, %w2;\n"
				          "\txor.b64 %w1, %w1, %w3;\n"
				          "\tmov.b128 %expected, {%w0, %w1};\n";
				before += synchronize;
			}
			std::string after = "\tld.shared.v2.u64 {%w2, %w3}, [%slot];\n";
			if ( returning )
			{
				before += "\tmov.b64 %w0, " + std::to_string( output_sentinel )
				    + ";\n\tmov.b64 %w1, " + std::to_string( ~output_sentinel )
				    + ";\n\tmov.b128 %old, {%w0, %w1};\n";
				after += "\tmov.b128 {%w0, %w1}, %old;\n"
				         "\tmad.lo.u64 %value, %w0, 1099511628211, %w1;\n"
				         "\tmad.lo.u64 %w2, %value, 1099511628211, %w2;\n";
			}
			after += "\tmad.lo.u64 %value, %w2, 1099511628211, %w3;\n";
			auto& item = add_probe( result,
			    prefix + ( exchange ? ".exch.b128" : ".cas.b128" ),
			    std::string( returning ? "%old, " : "_, " ) + "[%remote], "
			        + ( exchange ? "%replacement" : "%expected, %replacement" ),
			    cluster_4, true, std::move( before ), std::move( after ),
			    thread_inputs( result.size() ),
			    [ exchange, returning ]( const form&, std::span<const input> inputs,
			        std::size_t thread, unsigned mode ) -> std::uint64_t
			    {
				    const auto& source = inputs[ source_of( cluster_4, thread ) ];
				    const bool written = is_active( source, mode )
				        && ( exchange || ( source.c & 3 ) == 0 );
				    const auto& memory = written ? source : inputs[ thread ];
				    std::uint64_t value = memory.a;
				    if ( returning )
				    {
					    const auto& target
					        = inputs[ target_of( cluster_4, thread ) ];
					    const bool active = is_active( inputs[ thread ], mode );
					    const auto low = active ? target.a : output_sentinel;
					    const auto high = active ? target.b : ~output_sentinel;
					    value
					        += ( low * combine_factor + high ) * combine_factor;
				    }
				    return value * combine_factor + memory.b;
			    } );
			item.declarations += "\t.reg .b128 %old, %expected, %replacement;\n";
		}

		struct atomic_shape
		{
			atomic_kind kind;
			std::vector<scalar> types;
		};

		std::vector<atomic_shape> atomic_shapes( bool reduction )
		{
			const std::vector bitwise{ make_scalar( 'b', 32 ), make_scalar( 'b', 64 ) };
			std::vector<atomic_shape> result{ { atomic_kind::bitwise_and, bitwise },
			    { atomic_kind::bitwise_or, bitwise },
			    { atomic_kind::bitwise_xor, bitwise },
			    { atomic_kind::add,
			        { make_scalar( 'u', 32 ), make_scalar( 's', 32 ),
			            make_scalar( 'u', 64 ), make_scalar( 'f', 32 ),
			            make_scalar( 'f', 64 ) } },
			    { atomic_kind::increment, { make_scalar( 'u', 32 ) } },
			    { atomic_kind::decrement, { make_scalar( 'u', 32 ) } },
			    { atomic_kind::minimum,
			        { make_scalar( 'u', 32 ), make_scalar( 's', 32 ),
			            make_scalar( 'u', 64 ), make_scalar( 's', 64 ) } },
			    { atomic_kind::maximum,
			        { make_scalar( 'u', 32 ), make_scalar( 's', 32 ),
			            make_scalar( 'u', 64 ), make_scalar( 's', 64 ) } } };
			if ( !reduction )
			{
				result.push_back( { atomic_kind::exchange, bitwise } );
				result.push_back( { atomic_kind::compare_exchange,
				    { make_scalar( 'b', 16 ), make_scalar( 'b', 32 ),
				        make_scalar( 'b', 64 ) } } );
			}
			return result;
		}

		// A value probe in a cluster of four: `after` reads %value when %active and keeps the
		// sentinel otherwise.
		void add_value( std::vector<form>& result, std::string spelling,
		    std::string_view operands, std::string before, std::string after,
		    std::function<std::uint64_t( std::span<const input>, std::size_t )> compute )
		{
			add_probe(
			    result, std::move( spelling ), operands, cluster_4, true,
			    std::move( before ),
			    "\tmov.b64 %value, " + std::to_string( output_sentinel ) + ";\n"
			        + after,
			    thread_inputs( result.size() ),
			    [ compute = std::move( compute ) ]( const form&,
			        std::span<const input> inputs, std::size_t thread,
			        unsigned mode ) -> std::uint64_t
			    {
				    return is_active( inputs[ thread ], mode )
				        ? compute( inputs, thread )
				        : output_sentinel;
			    },
			    true );
		}

		std::uint64_t target_word( std::span<const input> inputs, std::size_t thread )
		{
			return inputs[ target_of( cluster_4, thread ) ].a;
		}

		void add_addressing( std::vector<form>& result )
		{
			add_value( result, "mapa.u64", "%w0, %shared_generic, %target", {},
			    "\t@%active ld.u64 %value, [%w0];\n", target_word );
			add_value( result, "mapa.shared::cluster.u32", "%e0, %slot, %target", {},
			    "\t@%active ld.shared::cluster.u64 %value, [%e0];\n", target_word );
			add_value( result, "mapa.shared::cluster.u32", "%e0, %slot, 0", {},
			    "\t@%active ld.shared::cluster.u64 %value, [%e0];\n",
			    []( std::span<const input> inputs, std::size_t thread )
			    { return inputs[ peer( cluster_4, thread, 0 ) ].a; } );
			add_value( result, "mapa.shared::cluster.u32", "%e0, cells, %target", {},
			    "\tmad.lo.u32 %e1, %lane, 32, %e0;\n"
			    "\t@%active ld.shared::cluster.u64 %value, [%e1];\n",
			    target_word );
			add_value( result, "mapa.shared::cluster.u64", "%w0, %slot64, %target", {},
			    "\t@%active ld.shared::cluster.u64 %value, [%w0];\n", target_word );
			add_value( result, "mapa.shared::cluster.u64", "%w0, cells, %target", {},
			    "\tmul.wide.u32 %w1, %lane, 32;\n\tadd.u64 %w1, %w1, %w0;\n"
			    "\t@%active ld.shared::cluster.u64 %value, [%w1];\n",
			    target_word );
			// mapa.u32 maps the low 32 bits of the generic address; the shared window's
			// generic high bits are the same in every cluster CTA.
			add_value( result, "mapa.u32", "%e0, %e1, %target",
			    "\tcvt.u32.u64 %e1, %shared_generic;\n",
			    "\tand.b64 %w1, %shared_generic, -4294967296;\n\tcvt.u64.u32 %w2, "
			    "%e0;\n"
			    "\tor.b64 %w1, %w1, %w2;\n\t@%active ld.u64 %value, [%w1];\n",
			    target_word );
			const auto target
			    = []( std::span<const input>, std::size_t thread ) -> std::uint64_t
			{ return target_rank( cluster_4, thread ); };
			add_value( result, "getctarank.shared::cluster.u32", "%e0, %remote", {},
			    "\t@%active cvt.u64.u32 %value, %e0;\n", target );
			add_value( result, "getctarank.shared::cluster.u32", "%e0, cells", {},
			    "\t@%active cvt.u64.u32 %value, %e0;\n",
			    []( std::span<const input>, std::size_t thread ) -> std::uint64_t
			    { return rank_of( cluster_4, thread ); } );
			add_value( result, "getctarank.u64", "%e0, %remote_generic", {},
			    "\t@%active cvt.u64.u32 %value, %e0;\n", target );
			add_value( result, "getctarank.u32", "%e0, %e1",
			    "\tcvt.u32.u64 %e1, %remote_generic;\n",
			    "\t@%active cvt.u64.u32 %value, %e0;\n", target );
			add_value( result, "getctarank.shared::cluster.u64", "%e0, %remote64", {},
			    "\t@%active cvt.u64.u32 %value, %e0;\n", target );
			add_value( result, "getctarank.shared::cluster.u64", "%e0, cells", {},
			    "\t@%active cvt.u64.u32 %value, %e0;\n",
			    []( std::span<const input>, std::size_t thread ) -> std::uint64_t
			    { return rank_of( cluster_4, thread ); } );
			add_value( result, "cvta.shared::cluster.u64", "%w0, %remote64", {},
			    "\t@%active ld.u64 %value, [%w0];\n", target_word );
			add_value( result, "cvta.shared::cluster.u64", "%w0, cells", {},
			    "\tmul.wide.u32 %w1, %lane, 32;\n\tadd.u64 %w1, %w1, %w0;\n"
			    "\t@%active ld.u64 %value, [%w1];\n",
			    []( std::span<const input> inputs, std::size_t thread )
			    { return inputs[ thread ].a; } );
			add_value( result, "cvta.to.shared::cluster.u64", "%w0, %remote_generic",
			    {}, "\t@%active ld.shared::cluster.u64 %value, [%w0];\n", target_word );
			// The address goes through a volatile shared reload so NVCC cannot fold the test
			// from the address's provenance.
			const auto test
			    = [ & ]( std::string_view address, std::string setup, bool expected )
			{
				add_value( result, "isspacep.shared::cluster", "%flag, %w1",
				    setup + "\tst.shared.u64 [%slot+24], " + std::string( address )
				        + ";\n\tld.volatile.shared.u64 %w1, [%slot+24];\n"
				        + ( expected ? "\tmov.pred %flag, 0;\n"
				                     : "\tmov.pred %flag, 1;\n" ),
				    "\t@%active selp.u64 %value, 1, 0, %flag;\n",
				    [ expected ](
				        std::span<const input>, std::size_t ) -> std::uint64_t
				    { return expected ? 1 : 0; } );
			};
			test( "%remote_generic", {}, true );
			test( "%shared_generic", {}, true );
			test( "%generic", "\tcvta.global.u64 %generic, %in;\n", false );
		}

		// Barriers and fences need cluster-uniform execution: a cluster whose guard skips the
		// instruction does not wait and does not read remote memory.
		void add_synchronization( std::vector<form>& result, std::string spelling,
		    cluster_shape cluster, std::string before, std::string after )
		{
			add_probe( result, std::move( spelling ), {}, cluster, false,
			    std::string( cluster_prologue ) + before,
			    after + "\tmov.b64 %value, " + std::to_string( output_sentinel )
			        + ";\n\t@%active ld.u64 %value, [%remote_generic];\n"
			          "\t@%active barrier.cluster.arrive;\n"
			          "\t@%active barrier.cluster.wait;\n",
			    uniform_inputs( result.size(), cluster ),
			    [ cluster ]( const form&, std::span<const input> inputs,
			        std::size_t thread, unsigned mode ) -> std::uint64_t
			    {
				    return is_active( inputs[ thread ], mode )
				        ? inputs[ target_of( cluster, thread ) ].a
				        : output_sentinel;
			    } );
		}

		void add_barriers( std::vector<form>& result )
		{
			for ( const auto aligned :
			    { std::string_view(), std::string_view( ".aligned" ) } )
			{
				for ( const auto arrive : { "", ".release", ".relaxed" } )
				{
					const bool relaxed
					    = std::string_view( arrive ) == ".relaxed";
					add_synchronization( result,
					    "barrier.cluster.arrive" + std::string( arrive )
					        + std::string( aligned ),
					    cluster_4, relaxed ? "\tfence.acq_rel.cluster;\n" : "",
					    "\t@%active barrier.cluster.wait;\n" );
				}
				for ( const auto wait : { "", ".acquire" } )
				{
					add_synchronization( result,
					    "barrier.cluster.wait" + std::string( wait )
					        + std::string( aligned ),
					    cluster_4, "\tbarrier.cluster.arrive;\n", {} );
				}
			}
			for ( const auto cluster : { cluster_1, cluster_2 } )
			{
				add_synchronization( result, "barrier.cluster.arrive", cluster, {},
				    "\t@%active barrier.cluster.wait;\n" );
				add_synchronization( result, "barrier.cluster.wait", cluster,
				    "\tbarrier.cluster.arrive;\n", {} );
			}
			for ( const auto fence :
			    { "fence.cluster", "fence.sc.cluster", "fence.acq_rel.cluster" } )
			{
				add_synchronization( result, fence, cluster_4, {},
				    "\tbarrier.cluster.arrive.relaxed;\n\tbarrier.cluster.wait;"
				    "\n" );
			}
		}

		// One-rank clusters map back to the caller's own shared window. Fold both
		// halves of the wide register or the final slot, including skipped writes.
		void add_wide_window( std::vector<form>& result, const std::string& prefix )
		{
			const bool load = prefix.starts_with( "ld" );
			auto& item = add_probe( result, prefix + ".b128",
			    load ? "%wide, [%remote64]" : "[%remote64], %wide", cluster_1, true,
			    "\tmov.b128 %wide, {%raw_b, %raw_c};\n",
			    load ? "\tmov.b128 {%w0, %w1}, %wide;\n"
			           "\tmad.lo.u64 %value, %w0, 1099511628211, %w1;\n"
			         : std::string( read_slot ),
			    thread_inputs( result.size() ),
			    [ load ]( const form&, std::span<const input> inputs,
			        std::size_t thread, unsigned mode ) -> std::uint64_t
			    {
				    const auto& value = inputs[ thread ];
				    return load == is_active( value, mode )
				        ? value.a * combine_factor + value.b
				        : value.b * combine_factor + value.c;
			    } );
			item.declarations += "\t.reg .b128 %wide;\n";
		}

		void require_window_guards( form& item )
		{
			item.boundaries[ 0 ].guard = 0;
			item.boundaries[ 1 ].guard = 1;
		}

		void add_window_variants( std::vector<form>& result )
		{
			// Outside the remote exchanges, target the issuing CTA to avoid peer races.
			std::unordered_set<std::string> exchanges;
			for ( const auto& item : result )
			{
				if ( item.spelling.contains( ".shared::cluster." ) )
				{
					exchanges.insert( item.spelling );
				}
			}
			for ( const bool store : { false, true } )
			{
				const std::string base = store ? "st" : "ld";
				const auto add = [ & ]( const std::string& prefix )
				{
					add_wide_window( result, prefix );
					require_window_guards( result.back() );
					for ( const auto& type : access_types() )
					{
						for ( const unsigned count : { 1u, 2u, 4u } )
						{
							if ( count * type.bits > 128 )
							{
								continue;
							}
							const auto vector = count == 1 ? ""
							    : count == 2               ? ".v2"
							                               : ".v4";
							if ( exchanges.contains( prefix + vector
							         + type_suffix( type ) ) )
							{
								continue;
							}
							if ( store )
							{
								add_remote_store( result, prefix,
								    type, count, cluster_1 );
							}
							else
							{
								add_remote_load( result, prefix,
								    type, count, cluster_1 );
							}
							require_window_guards( result.back() );
						}
					}
				};
				for ( const auto weak : { "", ".weak" } )
				{
					const auto prefix = base + weak + ".shared::cluster";
					add( prefix );
					constexpr const char* loads[]{
					    ".ca", ".cg", ".cs", ".lu", ".cv" };
					constexpr const char* stores[]{
					    ".wb", ".cg", ".cs", ".wt" };
					const auto operators = store
					    ? std::span<const char* const>( stores )
					    : std::span<const char* const>( loads );
					for ( const auto cache : operators )
					{
						add( prefix + cache );
					}
				}
				add( base + ".volatile.shared::cluster" );
				for ( const auto scope : { ".cta", ".cluster", ".gpu", ".sys" } )
				{
					add( base + ".relaxed" + scope + ".shared::cluster" );
					add( base + ( store ? ".release" : ".acquire" ) + scope
					    + ".shared::cluster" );
				}
			}
		}

		void add_shared_cluster_accesses( std::vector<form>& result )
		{
			for ( const auto& type : access_types() )
			{
				for ( const auto order : { "", ".weak", ".volatile",
				          ".relaxed.cluster", ".acquire.cluster" } )
				{
					add_remote_load( result,
					    "ld" + std::string( order ) + ".shared::cluster", type,
					    1, cluster_4 );
				}
				for ( const auto order : { "", ".weak", ".volatile",
				          ".relaxed.cluster", ".release.cluster" } )
				{
					add_remote_store( result,
					    "st" + std::string( order ) + ".shared::cluster", type,
					    1, cluster_4 );
				}
			}
			const auto word = make_scalar( 'u', 32 );
			for ( const auto scope : { ".cta", ".gpu", ".sys" } )
			{
				add_remote_load( result,
				    "ld.relaxed" + std::string( scope ) + ".shared::cluster", word,
				    1, cluster_4 );
				add_remote_load( result,
				    "ld.acquire" + std::string( scope ) + ".shared::cluster", word,
				    1, cluster_4 );
				add_remote_store( result,
				    "st.relaxed" + std::string( scope ) + ".shared::cluster", word,
				    1, cluster_4 );
				add_remote_store( result,
				    "st.release" + std::string( scope ) + ".shared::cluster", word,
				    1, cluster_4 );
			}
			for ( const auto order : { "", ".weak" } )
			{
				const auto prefix = std::string( order ) + ".shared::cluster";
				for ( const auto& type :
				    { make_scalar( 'u', 8 ), make_scalar( 's', 16 ),
				        make_scalar( 'b', 32 ), make_scalar( 'f', 32 ),
				        make_scalar( 'u', 64 ), make_scalar( 'f', 64 ) } )
				{
					add_remote_load(
					    result, "ld" + prefix, type, 2, cluster_4 );
					add_remote_store(
					    result, "st" + prefix, type, 2, cluster_4 );
					if ( type.bits <= 32 )
					{
						add_remote_load(
						    result, "ld" + prefix, type, 4, cluster_4 );
						add_remote_store(
						    result, "st" + prefix, type, 4, cluster_4 );
					}
				}
			}
			add_remote_load( result, "ld.shared::cluster", make_scalar( 's', 8 ), 1,
			    cluster_4, "%remote", 16 );
			add_remote_load(
			    result, "ld.shared::cluster", word, 1, cluster_4, "%remote64" );
			add_remote_store(
			    result, "st.shared::cluster", word, 1, cluster_4, "%remote64" );
			add_remote_load(
			    result, "ld.shared::cluster", word, 1, cluster_4, "%remote+4", 0, 4 );
			for ( const auto cluster : { cluster_1, cluster_2 } )
			{
				add_remote_load( result, "ld.shared::cluster", word, 1, cluster );
				add_remote_store( result, "st.shared::cluster", word, 1, cluster );
			}
		}

		void add_shared_cluster_atomics( std::vector<form>& result )
		{
			const std::array noftz{ scalar{ "f16", 16, false },
			    scalar{ "bf16", 16, false }, scalar{ "f16x2", 32, false },
			    scalar{ "bf16x2", 32, false }, scalar{ "f32", 32, false } };
			for ( const bool reduction : { false, true } )
			{
				const auto shapes = atomic_shapes( reduction );
				for ( const std::string_view order :
				    { "", ".relaxed", ".acquire", ".release", ".acq_rel" } )
				{
					if ( reduction
					    && ( order == ".acquire" || order == ".acq_rel" ) )
					{
						continue;
					}
					for ( const std::string_view scope :
					    { "", ".cta", ".cluster", ".gpu", ".sys" } )
					{
						const auto prefix
						    = std::string( reduction ? "red" : "atom" )
						    + std::string( order ) + std::string( scope )
						    + ".shared::cluster";
						for ( const auto& shape : shapes )
						{
							for ( const auto& type : shape.types )
							{
								add_remote_atomic( result, prefix,
								    shape.kind, type, cluster_4,
								    reduction );
							}
						}
						// Packed half adds give incorrect results on a peer
						// window on sm_120; use the issuing CTA's window.
						for ( const auto& type : noftz )
						{
							const auto cluster
							    = type.name.ends_with( "x2" )
							    ? cluster_1
							    : cluster_4;
							add_remote_atomic( result, prefix,
							    atomic_kind::add, type, cluster,
							    reduction, true );
						}
						if ( !reduction )
						{
							for ( const bool exchange :
							    { false, true } )
							{
								add_wide_remote_atomic( result,
								    prefix, exchange, true );
								if ( order.empty()
								    && scope.empty() )
								{
									add_wide_remote_atomic(
									    result, prefix,
									    exchange, false );
								}
							}
						}
					}
				}
			}
			for ( const bool exchange : { false, true } )
			{
				add_probe( result,
				    exchange ? "atom.shared::cluster.exch.b128"
				             : "st.shared::cluster.b128",
				    exchange ? "_, [%remote], -1" : "[%remote], -1", cluster_4,
				    true, {}, std::string( read_slot ),
				    thread_inputs( result.size() ),
				    []( const form&, std::span<const input> inputs,
				        std::size_t thread, unsigned mode )
				    {
					    return is_active(
					               inputs[ source_of( cluster_4, thread ) ],
					               mode )
					        ? ~std::uint64_t{} * combine_factor
					        : inputs[ thread ].a * combine_factor
					            + inputs[ thread ].b;
				    } );
			}
			add_remote_atomic( result, "atom.shared::cluster", atomic_kind::add,
			    make_scalar( 'u', 32 ), cluster_2, false );
			add_remote_atomic( result, "atom.acquire.cluster.shared::cluster",
			    atomic_kind::compare_exchange, make_scalar( 'b', 16 ), cluster_4, false,
			    false, true );
		}

		// Ordered `.cluster` accesses of .global, .shared{::cta} and generic addresses, without
		// a cluster launch (every CTA is its own cluster).
		void add_ordered_accesses( std::vector<form>& result )
		{
			struct space
			{
				std::string_view name;
				std::string_view load_address;
				std::string_view store_address;
				std::string_view setup;
			};
			constexpr space spaces[]{ { ".global", "%in", "%out", "" },
			    { "", "%generic", "%global",
			        "\tcvta.global.u64 %generic, %in;\n\tcvta.global.u64 %global, "
			        "%out;\n" },
			    { ".shared", "%slot", "%slot", "" },
			    { ".shared::cta", "%slot", "%slot", "" } };
			for ( const auto& place : spaces )
			{
				const bool shared = place.load_address == "%slot";
				for ( const auto& type : access_types() )
				{
					if ( !shared && place.name != ".global"
					    && type.name != "u32" && type.name != "s8"
					    && type.name != "u64" && type.name != "f32" )
					{
						continue;
					}
					const auto bits = load_bits( type );
					for ( const auto order : { ".relaxed", ".acquire" } )
					{
						add_probe( result,
						    "ld" + std::string( order ) + ".cluster"
						        + std::string( place.name )
						        + type_suffix( type ),
						    register_name( bits, 0 ) + ", ["
						        + std::string( place.load_address ) + "]",
						    no_cluster, false, std::string( place.setup ),
						    widen( bits, register_name( bits, 0 ) ),
						    thread_inputs( result.size() ),
						    [ type, bits ]( const form&,
						        std::span<const input> inputs,
						        std::size_t thread,
						        unsigned mode ) -> std::uint64_t
						    {
							    if ( !is_active(
							             inputs[ thread ], mode ) )
							    {
								    return fill( bits );
							    }
							    return loaded(
							        slot_of( inputs[ thread ] ), 0,
							        type, bits );
						    } );
						if ( shared )
						{
							require_window_guards( result.back() );
						}
					}
					for ( const auto order : { ".relaxed", ".release" } )
					{
						add_probe( result,
						    "st" + std::string( order ) + ".cluster"
						        + std::string( place.name )
						        + type_suffix( type ),
						    "[" + std::string( place.store_address ) + "], "
						        + register_name( type.bits, 1 ),
						    no_cluster, false,
						    std::string( place.setup )
						        + store_operands( type.bits, 2 ),
						    shared ? "\tld.shared.u64 %value, [%slot];\n"
						           : "\tld.global.u64 %value, [%out];\n",
						    thread_inputs( result.size() ),
						    [ type, shared ]( const form&,
						        std::span<const input> inputs,
						        std::size_t thread,
						        unsigned mode ) -> std::uint64_t
						    {
							    const auto& values = inputs[ thread ];
							    auto bytes = slot_of( values );
							    if ( !shared )
							    {
								    write( bytes, 0, 64,
								        output_sentinel );
							    }
							    if ( is_active( values, mode ) )
							    {
								    write( bytes, 0, type.bits,
								        stored_element( values,
								            type.bits, 1 ) );
							    }
							    return read( bytes, 0, 64 );
						    } );
						if ( shared )
						{
							require_window_guards( result.back() );
						}
					}
				}
			}
		}

		// Each CTA expects all incoming bytes from the previous rank on its mbarrier.
		// Cluster-uniform guards let active CTAs wait for phase 0 before reading.
		void add_async( std::vector<form>& result, std::string spelling, bool generic,
		    unsigned bits, unsigned count, const std::string& source_registers,
		    std::string before, std::function<void( slot&, const input& )> update )
		{
			const auto bytes = 32 * bits / 8 * count;
			const auto operands = generic
			    ? "[%remote_generic], " + source_registers + ", [%bar_generic]"
			    : "[%remote], " + source_registers + ", [%bar_remote]";
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), make_scalar( 'u', 64 ), operands ) );
			item.target = 90;
			item.cluster = cluster_4;
			item.declarations = std::string( declarations )
			    + "\t.shared .align 8 .b64 bar;\n\t.reg .b32 %bar_local;\n";
			item.declarations += generic ? "\t.reg .b64 %bar_generic;\n"
			                             : "\t.reg .b32 %bar_remote;\n";
			if ( bits == 128 )
			{
				item.declarations += "\t.reg .b128 %wide;\n";
			}
			auto inputs = uniform_inputs( result.size(), cluster_4 );
			for ( std::size_t thread = 0; thread < thread_count; thread += 2 )
			{
				inputs[ thread ].a %= 6;
				inputs[ thread ].b %= 6;
			}
			item.boundaries = std::move( inputs );
			item.reference = [ update = std::move( update ) ]( const form&,
			                     std::span<const input> launch_inputs,
			                     std::size_t thread, unsigned mode ) -> std::uint64_t
			{
				auto own = slot_of( launch_inputs[ thread ] );
				const auto& source
				    = launch_inputs[ source_of( cluster_4, thread ) ];
				if ( is_active( source, mode ) )
				{
					update( own, source );
				}
				return slot_result( own );
			};
			item.body = [ bytes, generic, before = std::move( before ) ](
			                const form& probe, std::ostream& out )
			{
				out << slot_prologue << cluster_prologue
				    << "\tsetp.eq.u32 %step, %lane, 0;\n\tand.pred %step, %step, "
				       "%active;\n"
				       "\t@%step mbarrier.init.shared::cta.b64 [bar], 1;\n"
				       "\t@%step mbarrier.arrive.expect_tx.shared::cta.b64 _, "
				       "[bar], "
				    << bytes << ";\n"
				    << synchronize << "\tmov.u32 %bar_local, bar;\n";
				if ( generic )
				{
					out << "\tcvt.u64.u32 %bar_generic, %bar_local;\n"
					       "\tcvta.shared.u64 %bar_generic, %bar_generic;\n"
					       "\tmapa.u64 %bar_generic, %bar_generic, %target;\n";
				}
				else
				{
					out << "\tmapa.shared::cluster.u32 %bar_remote, "
					       "%bar_local, "
					       "%target;\n";
				}
				out << before;
				write_dispatch( out, probe.instruction );
				// A short completion must fail the probe, not park an entire cluster.
				out << "done:\n\t@!%active bra waited;\n\tmov.u32 %temp, 65536;\n"
				       "waiting:\n"
				       "\tmbarrier.try_wait.parity.shared::cta.b64 %flag, [bar], "
				       "0, 1000;\n"
				       "\t@%flag bra waited;\n\tsub.u32 %temp, %temp, 1;\n"
				       "\tsetp.ne.u32 %flag, %temp, 0;\n\t@%flag bra waiting;\n"
				       "\ttrap;\nwaited:\n"
				    << synchronize << read_slot
				    << "\tst.global.u64 [%out], %value;\n";
			};
		}

		void add_cluster_async_forms( std::vector<form>& result, bool generic )
		{
			const std::string completion = generic
			    ? ".mbarrier::complete_tx::bytes"
			    : ".shared::cluster.mbarrier::complete_tx::bytes";
			for ( const auto prefix : { "st.async", "st.async.weak" } )
			{
				const auto base = prefix + completion;
				for ( const auto& type : access_types() )
				{
					if ( type.bits < 32 )
					{
						continue;
					}
					for ( unsigned count = 1; count * type.bits <= 128;
					    count *= 2 )
					{
						std::string sources;
						for ( unsigned i = 0; i < count; ++i )
						{
							sources += ( i == 0 ? "" : ", " )
							    + register_name( type.bits, i );
						}
						std::string vector;
						if ( count > 1 )
						{
							sources = "{" + sources + "}";
							vector = ".v" + std::to_string( count );
						}
						add_async( result,
						    base + vector + type_suffix( type ), generic,
						    type.bits, count, sources,
						    store_operands( type.bits, count ),
						    [ bits = type.bits, count ](
						        slot& own, const input& source )
						    {
							    for ( unsigned i = 0; i < count; ++i )
							    {
								    write( own, i * bits / 8, bits,
								        stored_element(
								            source, bits, i ) );
							    }
						    } );
					}
				}
				add_async( result, base + ".b128", generic, 128, 1, "%wide",
				    "\tmov.b128 %wide, {%raw_b, %raw_c};\n",
				    []( slot& own, const input& source )
				    {
					    write( own, 0, 64, source.b );
					    write( own, 8, 64, source.c );
				    } );
			}
			// Materialize -1 in a .b128 register to get a full 16-byte transaction.
			add_async( result, "st.async" + completion + ".b128", generic, 128, 1,
			    "%wide", "\tmov.b128 %wide, -1;\n",
			    []( slot& own, const input& )
			    {
				    write( own, 0, 64, ~std::uint64_t{} );
				    write( own, 8, 64, 0 );
			    } );
			const std::pair<atomic_kind, scalar> reductions[]{
			    { atomic_kind::increment, make_scalar( 'u', 32 ) },
			    { atomic_kind::decrement, make_scalar( 'u', 32 ) },
			    { atomic_kind::minimum, make_scalar( 'u', 32 ) },
			    { atomic_kind::minimum, make_scalar( 's', 32 ) },
			    { atomic_kind::maximum, make_scalar( 'u', 32 ) },
			    { atomic_kind::maximum, make_scalar( 's', 32 ) },
			    { atomic_kind::bitwise_and, make_scalar( 'b', 32 ) },
			    { atomic_kind::bitwise_or, make_scalar( 'b', 32 ) },
			    { atomic_kind::bitwise_xor, make_scalar( 'b', 32 ) },
			    { atomic_kind::add, make_scalar( 'u', 32 ) },
			    { atomic_kind::add, make_scalar( 's', 32 ) },
			    { atomic_kind::add, make_scalar( 'u', 64 ) } };
			for ( const auto& [ kind, type ] : reductions )
			{
				const auto operand = register_name( type.bits, 1 );
				add_async( result,
				    "red.async.relaxed.cluster" + completion + "."
				        + std::string( atomic_names[ std::to_underlying( kind ) ] )
				        + type_suffix( type ),
				    generic, type.bits, 1, operand,
				    type.bits == 64 ? "\tmov.b64 " + operand + ", %raw_b;\n"
				                    : "\tcvt.u32.u64 " + operand + ", %raw_b;\n",
				    [ kind, type ]( slot& own, const input& source )
				    {
					    write( own, 0, type.bits,
					        apply( kind, type, read( own, 0, type.bits ),
					            source.b, 0 ) );
				    } );
			}
		}

		// Even .mmio targets ordinary device memory. The host initializes and observes
		// the entire lane word; the kernel never reads back an outstanding release.
		void add_async_release( std::vector<form>& result, const std::string& qualifiers,
		    bool global, const scalar& type, bool reduction )
		{
			const auto spelling = ( reduction ? "red.async" : "st.async" ) + qualifiers
			    + ( reduction ? ".add" : "" ) + type_suffix( type );
			const auto narrow = type.bits == 8;
			auto& item = result.emplace_back( make_form( spelling, type,
			    std::string( global ? "[%out], " : "[%generic], " )
			        + ( narrow ? "%byte" : "%b" ),
			    64 ) );
			item.target = 100;
			if ( narrow )
			{
				item.declarations = "\t.reg .b8 %byte;\n";
			}
			item.boundaries = standard_boundaries( type.bits );
			item.body = [ global, narrow ]( const form& probe, std::ostream& out )
			{
				if ( !global )
				{
					out << "\tcvta.global.u64 %generic, %out;\n";
				}
				if ( narrow )
				{
					out << "\tcvt.u8.u64 %byte, %raw_b;\n";
				}
				write_dispatch( out, probe.instruction );
				out << "done:\n";
			};
			item.reference = lane_reference(
			    [ reduction ]( const form& probe, const input& values, std::size_t )
			    {
				    const auto field = mask( probe.type.bits );
				    const auto value
				        = reduction ? output_sentinel + values.b : values.b;
				    return ( output_sentinel & ~field ) | ( value & field );
			    } );
		}

		void add_async_forms( std::vector<form>& result )
		{
			add_cluster_async_forms( result, false );
			add_cluster_async_forms( result, true );
			for ( const auto order :
			    { ".release.gpu", ".release.sys", ".mmio.release.sys" } )
			{
				for ( const bool global : { false, true } )
				{
					const auto qualifiers
					    = std::string( order ) + ( global ? ".global" : "" );
					for ( const auto& type : access_types() )
					{
						add_async_release(
						    result, qualifiers, global, type, false );
						if ( type.bits >= 32
						    && ( type.name.front() == 'u'
						        || type.name.front() == 's' ) )
						{
							add_async_release( result, qualifiers,
							    global, type, true );
						}
					}
				}
			}
		}
	}

	std::vector<form> cluster_forms()
	{
		std::vector<form> result;
		add_addressing( result );
		add_barriers( result );
		add_shared_cluster_accesses( result );
		add_window_variants( result );
		add_shared_cluster_atomics( result );
		add_ordered_accesses( result );
		add_async_forms( result );
		return result;
	}
}
