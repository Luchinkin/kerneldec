#include "families.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		enum class video_kind : std::uint8_t
		{
			add,
			subtract,
			absolute_difference,
			minimum,
			maximum,
			shift_left,
			shift_right,
			compare,
			average,
		};

		enum class secondary_kind : std::uint8_t
		{
			none,
			add,
			minimum,
			maximum,
		};

		constexpr unsigned word_part = 6;
		constexpr std::array<std::string_view, 7> part_names{
		    ".b0", ".b1", ".b2", ".b3", ".h0", ".h1", "" };
		constexpr std::array<std::string_view, 6> relation_names{
		    "eq", "ne", "lt", "le", "gt", "ge" };

		std::int64_t part_value( std::uint64_t raw, unsigned part, bool is_signed )
		{
			const unsigned shift = part < 4 ? 8 * part
			    : part < 6                  ? 16 * ( part - 4 )
			                                : 0;
			const unsigned bits = part < 4 ? 8 : part < 6 ? 16 : 32;
			return std::bit_cast<std::int64_t>(
			    extend( ( raw & mask( 32 ) ) >> shift, bits, is_signed ) );
		}

		std::int64_t signed_word( std::uint64_t raw )
		{
			return part_value( raw, word_part, true );
		}

		bool holds( unsigned relation, std::int64_t x, std::int64_t y )
		{
			switch ( relation )
			{
			case 0:
				return x == y;
			case 1:
				return x != y;
			case 2:
				return x < y;
			case 3:
				return x <= y;
			case 4:
				return x > y;
			default:
				return x >= y;
			}
		}

		std::int64_t clamp( std::int64_t value, std::int64_t low, std::int64_t high )
		{
			return std::min( std::max( value, low ), high );
		}

		std::int64_t word_low( bool is_signed )
		{
			return is_signed ? -2147483648ll : 0;
		}

		std::int64_t word_high( bool is_signed )
		{
			return is_signed ? 2147483647ll : 4294967295ll;
		}

		std::int64_t wrap34( std::int64_t value )
		{
			const auto bits = std::bit_cast<std::uint64_t>( value ) & mask( 34 );
			return ( bits >> 33 ) != 0
			    ? static_cast<std::int64_t>( bits ) - ( 1ll << 34 )
			    : static_cast<std::int64_t>( bits );
		}

		std::string type_text( bool is_signed )
		{
			return is_signed ? ".s32" : ".u32";
		}

		struct scalar_spelling
		{
			video_kind kind{};
			bool destination_signed{};
			bool left_signed{};
			bool right_signed{};
			bool saturate{};
			bool clamp_shift{};
			secondary_kind secondary{};
			unsigned destination_part = word_part;
			unsigned left_part = word_part;
			unsigned right_part = word_part;
			unsigned relation{};
		};

		bool is_shift( video_kind kind )
		{
			return kind == video_kind::shift_left || kind == video_kind::shift_right;
		}

		std::uint64_t scalar_video( const scalar_spelling& spelling, const input& values )
		{
			const auto x
			    = part_value( values.a, spelling.left_part, spelling.left_signed );
			const auto y
			    = part_value( values.b, spelling.right_part, spelling.right_signed );
			const auto c = values.c & mask( 32 );
			const bool shift = is_shift( spelling.kind );
			std::int64_t t{};
			switch ( spelling.kind )
			{
			case video_kind::add:
				t = x + y;
				break;
			case video_kind::subtract:
				t = x - y;
				break;
			case video_kind::absolute_difference:
				t = x < y ? y - x : x - y;
				break;
			case video_kind::minimum:
				t = std::min( x, y );
				break;
			case video_kind::maximum:
				t = std::max( x, y );
				break;
			case video_kind::shift_left:
			case video_kind::shift_right:
			{
				const auto amount = static_cast<std::uint64_t>( y );
				const auto count = static_cast<unsigned>( spelling.clamp_shift
				        ? std::min<std::uint64_t>( amount, 32 )
				        : amount & 31 );
				t = spelling.kind == video_kind::shift_left
				    ? std::bit_cast<std::int64_t>(
				          std::bit_cast<std::uint64_t>( x ) << count )
				    : x >> count;
				break;
			}
			case video_kind::compare:
				t = holds( spelling.relation, x, y ) ? 1 : 0;
				break;
			case video_kind::average:
				break;
			}
			const bool is_signed = spelling.kind == video_kind::compare
			    ? spelling.left_signed
			    : spelling.destination_signed;
			if ( spelling.destination_part != word_part )
			{
				const unsigned part = spelling.destination_part;
				const unsigned bits = part < 4 ? 8 : 16;
				const unsigned offset = part < 4 ? 8 * part : 16 * ( part - 4 );
				if ( spelling.saturate && shift )
				{
					t = clamp( wrap34( t ), word_low( is_signed ),
					    word_high( is_signed ) );
				}
				else if ( spelling.saturate )
				{
					const auto high = static_cast<std::int64_t>(
					    mask( bits - ( is_signed ? 1 : 0 ) ) );
					t = t < 0 || t > high ? high : t;
				}
				const auto field = mask( bits ) << offset;
				return ( ( std::bit_cast<std::uint64_t>( t ) << offset ) & field )
				    | ( c & ~field & mask( 32 ) );
			}
			bool low_word = spelling.kind == video_kind::add
			    || spelling.kind == video_kind::subtract;
			if ( spelling.saturate )
			{
				if ( shift )
				{
					t = clamp( wrap34( t ), word_low( is_signed ),
					    word_high( is_signed ) );
					low_word = true;
				}
				else if ( is_signed )
				{
					t = clamp( t, word_low( true ), word_high( true ) );
				}
				else if ( t < 0 )
				{
					t = 0;
				}
			}
			const auto low = std::bit_cast<std::uint64_t>( t ) & mask( 32 );
			if ( spelling.secondary == secondary_kind::none )
			{
				return low;
			}
			if ( spelling.secondary == secondary_kind::add )
			{
				return ( low + c ) & mask( 32 );
			}
			const bool minimum = spelling.secondary == secondary_kind::minimum;
			if ( is_signed )
			{
				const auto value = low_word ? signed_word( low ) : t;
				const auto other = signed_word( c );
				return std::bit_cast<std::uint64_t>( minimum
				               ? std::min( value, other )
				               : std::max( value, other ) )
				    & mask( 32 );
			}
			// In unsigned min/max, a low word with bit 31 set or a negative exact
			// result compares greater than any 32-bit c on hardware.
			const auto value = low_word
			    ? low | ( ( low >> 31 ) != 0 ? std::uint64_t{ 1 } << 32 : 0 )
			    : std::bit_cast<std::uint64_t>( t );
			return ( minimum ? std::min( value, c ) : std::max( value, c ) )
			    & mask( 32 );
		}

		std::string scalar_text( const scalar_spelling& spelling )
		{
			constexpr std::array<std::string_view, 9> names{ "vadd", "vsub", "vabsdiff",
			    "vmin", "vmax", "vshl", "vshr", "vset", "" };
			std::string text( names[ static_cast<unsigned>( spelling.kind ) ] );
			if ( spelling.kind == video_kind::compare )
			{
				text += type_text( spelling.left_signed )
				    + type_text( spelling.right_signed ) + "."
				    + std::string( relation_names[ spelling.relation ] );
			}
			else
			{
				text += type_text( spelling.destination_signed )
				    + type_text( spelling.left_signed )
				    + type_text( spelling.right_signed );
				if ( spelling.saturate )
				{
					text += ".sat";
				}
				if ( is_shift( spelling.kind ) )
				{
					text += spelling.clamp_shift ? ".clamp" : ".wrap";
				}
			}
			constexpr std::array<std::string_view, 4> secondaries{
			    "", ".add", ".min", ".max" };
			text += secondaries[ static_cast<unsigned>( spelling.secondary ) ];
			return text;
		}

		std::string scalar_operands( const scalar_spelling& spelling )
		{
			auto text = "%d" + std::string( part_names[ spelling.destination_part ] )
			    + ", %a" + std::string( part_names[ spelling.left_part ] ) + ", %b"
			    + std::string( part_names[ spelling.right_part ] );
			if ( spelling.secondary != secondary_kind::none
			    || spelling.destination_part != word_part )
			{
				text += ", %c";
			}
			return text;
		}

		struct multiply_add_spelling
		{
			bool destination_signed{};
			bool left_signed{};
			bool right_signed{};
			bool plus_one{};
			bool saturate{};
			unsigned shift{};
			bool negate_left{};
			bool negate_right{};
			bool negate_addend{};
			unsigned left_part = word_part;
			unsigned right_part = word_part;
		};

		// Hardware sign-extends whole-word a and b regardless of type, always
		// sign-extends c, and treats unsigned shifted results as 64-bit values.
		std::uint64_t multiply_add_video(
		    const multiply_add_spelling& spelling, const input& values )
		{
			const auto x = part_value( values.a, spelling.left_part,
			    spelling.left_signed || spelling.left_part == word_part );
			const auto y = part_value( values.b, spelling.right_part,
			    spelling.right_signed || spelling.right_part == word_part );
			const auto c = signed_word( values.c );
			const bool negate_product = spelling.negate_left != spelling.negate_right;
			const bool signed_result = spelling.left_signed || spelling.right_signed
			    || negate_product || spelling.negate_addend;
			const auto product = x * y;
			auto t = spelling.plus_one   ? product + c + 1
			    : negate_product         ? c - product
			    : spelling.negate_addend ? product - c
			                             : product + c;
			t >>= spelling.shift;
			if ( spelling.saturate )
			{
				if ( signed_result )
				{
					t = clamp( t, word_low( true ), word_high( true ) );
				}
				else if ( spelling.shift != 0 && t < 0 )
				{
					t = word_high( false );
				}
				else
				{
					t = clamp( t, 0, word_high( false ) );
				}
			}
			return std::bit_cast<std::uint64_t>( t ) & mask( 32 );
		}

		std::string multiply_add_text( const multiply_add_spelling& spelling )
		{
			std::string text = "vmad" + type_text( spelling.destination_signed )
			    + type_text( spelling.left_signed )
			    + type_text( spelling.right_signed );
			if ( spelling.plus_one )
			{
				text += ".po";
			}
			if ( spelling.saturate )
			{
				text += ".sat";
			}
			if ( spelling.shift != 0 )
			{
				text += ".shr" + std::to_string( spelling.shift );
			}
			return text;
		}

		std::string multiply_add_operands( const multiply_add_spelling& spelling )
		{
			return std::string( "%d, " ) + ( spelling.negate_left ? "-" : "" ) + "%a"
			    + std::string( part_names[ spelling.left_part ] ) + ", "
			    + ( spelling.negate_right ? "-" : "" ) + "%b"
			    + std::string( part_names[ spelling.right_part ] ) + ", "
			    + ( spelling.negate_addend ? "-" : "" ) + "%c";
		}

		struct simd_spelling
		{
			video_kind kind{};
			unsigned relation{};
			unsigned lanes{};
			bool destination_signed{};
			bool left_signed{};
			bool right_signed{};
			bool saturate{};
			bool accumulate{};
			unsigned mask{};
			std::array<unsigned, 4> left{};
			std::array<unsigned, 4> right{};
			bool explicit_mask{};
			bool explicit_left{};
			bool explicit_right{};
		};

		// PTX ISA 9.7.20.2, confirmed on hardware.
		std::uint64_t simd_video( const simd_spelling& spelling, const input& values )
		{
			const unsigned bits = 32 / spelling.lanes;
			const auto pair
			    = ( ( values.b & mask( 32 ) ) << 32 ) | ( values.a & mask( 32 ) );
			const auto c = values.c & mask( 32 );
			std::uint64_t result = spelling.accumulate ? c : 0;
			for ( unsigned lane = 0; lane < spelling.lanes; ++lane )
			{
				const auto x = std::bit_cast<std::int64_t>(
				    extend( pair >> ( bits * spelling.left[ lane ] ), bits,
				        spelling.left_signed ) );
				const auto y = std::bit_cast<std::int64_t>(
				    extend( pair >> ( bits * spelling.right[ lane ] ), bits,
				        spelling.right_signed ) );
				std::int64_t t{};
				switch ( spelling.kind )
				{
				case video_kind::add:
					t = x + y;
					break;
				case video_kind::subtract:
					t = x - y;
					break;
				case video_kind::average:
					t = x + y >= 0 ? ( x + y + 1 ) >> 1 : ( x + y ) >> 1;
					break;
				case video_kind::absolute_difference:
					t = x < y ? y - x : x - y;
					break;
				case video_kind::minimum:
					t = std::min( x, y );
					break;
				case video_kind::maximum:
					t = std::max( x, y );
					break;
				case video_kind::compare:
					t = holds( spelling.relation, x, y ) ? 1 : 0;
					break;
				case video_kind::shift_left:
				case video_kind::shift_right:
					break;
				}
				if ( spelling.saturate )
				{
					t = spelling.destination_signed
					    ? clamp( t, -( 1ll << ( bits - 1 ) ),
					          ( 1ll << ( bits - 1 ) ) - 1 )
					    : clamp(
					          t, 0, static_cast<std::int64_t>( mask( bits ) ) );
				}
				const bool selected = ( ( spelling.mask >> lane ) & 1u ) != 0;
				if ( spelling.accumulate )
				{
					result += selected ? std::bit_cast<std::uint64_t>( t ) : 0;
				}
				else
				{
					const auto lane_value = selected
					    ? std::bit_cast<std::uint64_t>( t )
					    : c >> ( bits * lane );
					result |= ( lane_value & mask( bits ) ) << ( bits * lane );
				}
			}
			return result & mask( 32 );
		}

		std::string simd_text( const simd_spelling& spelling )
		{
			constexpr std::array<std::string_view, 9> names{
			    "vadd", "vsub", "vabsdiff", "vmin", "vmax", "", "", "vset", "vavrg" };
			std::string text
			    = std::string( names[ static_cast<unsigned>( spelling.kind ) ] )
			    + std::to_string( spelling.lanes );
			if ( spelling.kind == video_kind::compare )
			{
				text += type_text( spelling.left_signed )
				    + type_text( spelling.right_signed ) + "."
				    + std::string( relation_names[ spelling.relation ] );
			}
			else
			{
				text += type_text( spelling.destination_signed )
				    + type_text( spelling.left_signed )
				    + type_text( spelling.right_signed );
			}
			if ( spelling.saturate )
			{
				text += ".sat";
			}
			if ( spelling.accumulate )
			{
				text += ".add";
			}
			return text;
		}

		std::string lane_text( const simd_spelling& spelling,
		    const std::array<unsigned, 4>& lanes, bool written )
		{
			if ( !written )
			{
				return "";
			}
			std::string text( 1, '.' );
			text += spelling.lanes == 2 ? 'h' : 'b';
			for ( unsigned lane = spelling.lanes; lane-- > 0; )
			{
				text += static_cast<char>( '0' + lanes[ lane ] );
			}
			return text;
		}

		std::string simd_operands( const simd_spelling& spelling )
		{
			std::string mask_text;
			if ( spelling.explicit_mask )
			{
				mask_text = spelling.lanes == 2 ? ".h" : ".b";
				for ( unsigned lane = spelling.lanes; lane-- > 0; )
				{
					if ( ( ( spelling.mask >> lane ) & 1u ) != 0 )
					{
						mask_text += static_cast<char>( '0' + lane );
					}
				}
			}
			return "%d" + mask_text + ", %a"
			    + lane_text( spelling, spelling.left, spelling.explicit_left ) + ", %b"
			    + lane_text( spelling, spelling.right, spelling.explicit_right )
			    + ", %c";
		}

		constexpr std::array<std::uint64_t, 16> packed_left{ 0, 1, 0x7f, 0x80, 0xff, 0x7fff,
		    0x8000, 0xffff, 0x7fffffff, 0x80000000, 0xffffffff, 0x807f01ff, 0x01ff807f,
		    0x7fff8001, 0x80017fff, 0x12345678 };
		constexpr std::array<std::uint64_t, 12> packed_right{ 0, 1, 0x7f, 0x80, 0xff,
		    0x8000, 0xffff, 0x80000000, 0xffffffff, 0x7f80ff01, 0xff017f80, 0x7fff0080 };
		constexpr std::array<std::uint64_t, 12> shift_amounts{
		    0, 1, 7, 8, 16, 31, 32, 33, 0x1f1f1f1f, 0x20202020, 0x21212121, 0xffffffff };

		// ptxas 13.5 ignores the guard of vadd4/vsub4.u32.u32.u32.add with the full mask and
		// default selectors; those forms branch around the unguarded instruction.
		bool mispredicated( const simd_spelling& spelling )
		{
			const bool default_lanes
			    = spelling.left == std::array<unsigned, 4>{ 0, 1, 2, 3 }
			    && spelling.right == std::array<unsigned, 4>{ 4, 5, 6, 7 };
			return ( spelling.kind == video_kind::add
			           || spelling.kind == video_kind::subtract )
			    && spelling.lanes == 4 && spelling.accumulate && spelling.mask == 15
			    && !spelling.destination_signed && !spelling.left_signed
			    && !spelling.right_signed && default_lanes;
		}

		void write_branch_guarded_body( const form& item, std::ostream& out )
		{
			out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n"
			    << "\tbra execute;\npositive:\n\t@!%guard bra done;\n\tbra execute;\n"
			    << "negative:\n\t@%guard bra done;\nexecute:\n\t" << item.instruction
			    << '\n';
			write_result( out, item );
		}

		struct form_builder
		{
			std::vector<form>& result;
			std::vector<input> packed = boundary_inputs( packed_left, packed_right );
			std::vector<input> shifts = boundary_inputs( packed_left, shift_amounts );

			template <typename Compute>
			form& add( std::string spelling, const std::string& operands,
			    const std::vector<input>& boundaries, Compute compute )
			{
				auto& item = result.emplace_back( make_form(
				    std::move( spelling ), make_scalar( 'u', 32 ), operands ) );
				item.boundaries = boundaries;
				item.reference = lane_reference(
				    [ compute ]( const form&, const input& values, std::size_t )
				    { return static_cast<std::uint64_t>( compute( values ) ); } );
				return item;
			}

			void scalar( const scalar_spelling& spelling )
			{
				add( scalar_text( spelling ), scalar_operands( spelling ),
				    is_shift( spelling.kind ) ? shifts : packed,
				    [ spelling ]( const input& values )
				    { return scalar_video( spelling, values ); } );
			}

			void multiply_add( const multiply_add_spelling& spelling )
			{
				add( multiply_add_text( spelling ),
				    multiply_add_operands( spelling ), packed,
				    [ spelling ]( const input& values )
				    { return multiply_add_video( spelling, values ); } );
			}

			void simd( const simd_spelling& spelling )
			{
				auto& item = add( simd_text( spelling ), simd_operands( spelling ),
				    packed, [ spelling ]( const input& values )
				    { return simd_video( spelling, values ); } );
				if ( mispredicated( spelling ) )
				{
					item.body = write_branch_guarded_body;
				}
			}
		};

		// Type combinations (d, a, b) as bits 2, 1, 0 of the index.
		constexpr bool type_bit( unsigned types, unsigned bit )
		{
			return ( ( types >> bit ) & 1u ) != 0;
		}

		constexpr std::array arithmetic_kinds{ video_kind::add, video_kind::subtract,
		    video_kind::absolute_difference, video_kind::minimum, video_kind::maximum };
		constexpr std::array simd_kinds{ video_kind::add, video_kind::subtract,
		    video_kind::average, video_kind::absolute_difference, video_kind::minimum,
		    video_kind::maximum };

		// Subword inputs alone miss whole-word overflow and sign extension.
		void append_word_matrix( form_builder& out )
		{
			const auto scalar = [ &out ]( scalar_spelling spelling )
			{
				for ( const auto secondary :
				    { secondary_kind::none, secondary_kind::add,
				        secondary_kind::minimum, secondary_kind::maximum } )
				{
					spelling.secondary = secondary;
					out.scalar( spelling );
				}
			};
			for ( unsigned types = 0; types < 8; ++types )
			{
				const bool d = type_bit( types, 2 );
				const bool a = type_bit( types, 1 );
				const bool b = type_bit( types, 0 );
				for ( const bool saturate : { false, true } )
				{
					for ( const auto kind : arithmetic_kinds )
					{
						scalar( { kind, d, a, b, saturate } );
					}
					for ( const bool plus_one : { false, true } )
					{
						for ( const unsigned shift : { 0u, 7u, 15u } )
						{
							out.multiply_add( { d, a, b, plus_one,
							    saturate, shift } );
						}
					}
				}
			}
			for ( unsigned types = 0; types < 4; ++types )
			{
				const bool first = type_bit( types, 1 );
				const bool second = type_bit( types, 0 );
				for ( const auto kind :
				    { video_kind::shift_left, video_kind::shift_right } )
				{
					for ( const bool saturate : { false, true } )
					{
						for ( const bool clamp_shift : { false, true } )
						{
							// Shift amounts are always .u32.
							scalar( { kind, first, second, false,
							    saturate, clamp_shift } );
						}
					}
				}
				for ( unsigned relation = 0; relation < relation_names.size();
				    ++relation )
				{
					scalar_spelling spelling{
					    video_kind::compare, false, first, second };
					spelling.relation = relation;
					scalar( spelling );
				}
			}
		}

		simd_spelling full_width( video_kind kind, unsigned lanes, unsigned types )
		{
			simd_spelling spelling{ kind };
			spelling.lanes = lanes;
			spelling.destination_signed = type_bit( types, 2 );
			spelling.left_signed = type_bit( types, 1 );
			spelling.right_signed = type_bit( types, 0 );
			spelling.mask = ( 1u << lanes ) - 1u;
			for ( unsigned lane = 0; lane < lanes; ++lane )
			{
				spelling.left[ lane ] = lane;
				spelling.right[ lane ] = lane + lanes;
			}
			return spelling;
		}

		// PTX 9.7.20.2: .sat is a merge mode, never combined with .add.
		void append_simd_matrix( form_builder& out )
		{
			for ( const unsigned lanes : { 2u, 4u } )
			{
				for ( const auto kind : simd_kinds )
				{
					for ( unsigned types = 0; types < 8; ++types )
					{
						auto spelling = full_width( kind, lanes, types );
						out.simd( spelling );
						spelling.saturate = true;
						out.simd( spelling );
						spelling.saturate = false;
						spelling.accumulate = true;
						out.simd( spelling );
					}
				}
				for ( unsigned types = 0; types < 4; ++types )
				{
					for ( unsigned relation = 0;
					    relation < relation_names.size(); ++relation )
					{
						auto spelling = full_width(
						    video_kind::compare, lanes, types );
						spelling.relation = relation;
						out.simd( spelling );
						spelling.accumulate = true;
						out.simd( spelling );
					}
				}
			}
		}

		void append_scalar_selectors( form_builder& out )
		{
			unsigned rotation = 0;
			const auto next_part = [ &rotation ] { return rotation++ % 7; };
			for ( const auto kind : arithmetic_kinds )
			{
				for ( unsigned types = 0; types < 8; ++types )
				{
					for ( const bool saturate : { false, true } )
					{
						scalar_spelling spelling{ kind,
						    type_bit( types, 2 ), type_bit( types, 1 ),
						    type_bit( types, 0 ), saturate };
						spelling.left_part = next_part();
						spelling.right_part = next_part();
						out.scalar( spelling );
					}
				}
				unsigned types = 1;
				for ( const auto secondary : { secondary_kind::add,
				          secondary_kind::minimum, secondary_kind::maximum } )
				{
					for ( const bool saturate : { false, true } )
					{
						for ( unsigned repeat = 0; repeat < 2; ++repeat )
						{
							types = ( types * 5 + 3 ) % 8;
							scalar_spelling spelling{ kind,
							    type_bit( types, 2 ),
							    type_bit( types, 1 ),
							    type_bit( types, 0 ), saturate };
							spelling.secondary = secondary;
							spelling.left_part = next_part();
							spelling.right_part = next_part();
							out.scalar( spelling );
						}
					}
				}
				for ( unsigned part = 0; part < 6; ++part )
				{
					for ( const bool saturate : { false, true } )
					{
						types = ( types * 5 + 3 ) % 8;
						scalar_spelling spelling{ kind,
						    type_bit( types, 2 ), type_bit( types, 1 ),
						    type_bit( types, 0 ), saturate };
						spelling.destination_part = part;
						spelling.left_part = next_part();
						spelling.right_part = next_part();
						out.scalar( spelling );
					}
				}
			}
			for ( const auto kind :
			    { video_kind::shift_left, video_kind::shift_right } )
			{
				for ( unsigned types = 0; types < 4; ++types )
				{
					for ( const bool saturate : { false, true } )
					{
						for ( const bool clamp_shift : { false, true } )
						{
							scalar_spelling spelling{ kind,
							    type_bit( types, 1 ),
							    type_bit( types, 0 ), false, saturate,
							    clamp_shift };
							spelling.left_part = next_part();
							spelling.right_part = next_part();
							out.scalar( spelling );
						}
					}
				}
				unsigned types = 0;
				for ( const auto secondary : { secondary_kind::add,
				          secondary_kind::minimum, secondary_kind::maximum } )
				{
					for ( const bool saturate : { false, true } )
					{
						types = ( types + 1 ) % 4;
						scalar_spelling spelling{ kind,
						    type_bit( types, 1 ), type_bit( types, 0 ),
						    false, saturate, ( types & 1u ) == 0 };
						spelling.secondary = secondary;
						spelling.left_part = next_part();
						spelling.right_part = next_part();
						out.scalar( spelling );
					}
				}
				for ( unsigned part = 0; part < 6; ++part )
				{
					for ( const bool saturate : { false, true } )
					{
						types = ( types + 1 ) % 4;
						scalar_spelling spelling{ kind,
						    type_bit( types, 1 ), type_bit( types, 0 ),
						    false, saturate, part % 2 == 0 };
						spelling.destination_part = part;
						spelling.left_part = next_part();
						spelling.right_part = next_part();
						out.scalar( spelling );
					}
				}
			}
			for ( unsigned types = 0; types < 4; ++types )
			{
				for ( unsigned relation = 0; relation < 6; ++relation )
				{
					scalar_spelling spelling{ video_kind::compare, false,
					    type_bit( types, 1 ), type_bit( types, 0 ) };
					spelling.relation = relation;
					spelling.left_part = next_part();
					spelling.right_part = next_part();
					out.scalar( spelling );
				}
				for ( const auto secondary : { secondary_kind::add,
				          secondary_kind::minimum, secondary_kind::maximum } )
				{
					scalar_spelling spelling{ video_kind::compare, false,
					    type_bit( types, 1 ), type_bit( types, 0 ) };
					spelling.relation
					    = ( types + static_cast<unsigned>( secondary ) ) % 6;
					spelling.secondary = secondary;
					spelling.left_part = next_part();
					spelling.right_part = next_part();
					out.scalar( spelling );
				}
			}
			for ( unsigned part = 0; part < 6; ++part )
			{
				scalar_spelling spelling{
				    video_kind::compare, false, part % 2 == 1, part / 2 == 1 };
				spelling.relation = part;
				spelling.destination_part = part;
				spelling.left_part = next_part();
				spelling.right_part = next_part();
				out.scalar( spelling );
			}
		}

		void append_multiply_add_selectors( form_builder& out )
		{
			unsigned rotation = 3;
			const auto next_part = [ &rotation ] { return rotation++ % 7; };
			struct modifiers
			{
				bool plus_one;
				bool saturate;
				unsigned shift;
				bool negate_left;
				bool negate_right;
				bool negate_addend;
			};
			constexpr std::array variants{
			    modifiers{ false, false, 0, false, false, false },
			    modifiers{ false, true, 0, false, false, false },
			    modifiers{ false, false, 7, false, false, false },
			    modifiers{ false, true, 15, false, false, false },
			    modifiers{ true, false, 0, false, false, false },
			    modifiers{ true, true, 7, false, false, false },
			    modifiers{ false, false, 15, true, false, false },
			    modifiers{ false, true, 0, false, true, false },
			    modifiers{ false, true, 7, true, true, false },
			    modifiers{ false, false, 0, false, false, true },
			    modifiers{ false, true, 15, false, false, true },
			    modifiers{ false, true, 0, true, true, true } };
			unsigned types = 0;
			for ( const auto& variant : variants )
			{
				for ( unsigned repeat = 0; repeat < 2; ++repeat )
				{
					types = ( types * 5 + 1 ) % 8;
					multiply_add_spelling spelling{ type_bit( types, 2 ),
					    type_bit( types, 1 ), type_bit( types, 0 ),
					    variant.plus_one, variant.saturate, variant.shift,
					    variant.negate_left, variant.negate_right,
					    variant.negate_addend };
					spelling.left_part = next_part();
					spelling.right_part = next_part();
					out.multiply_add( spelling );
				}
			}
		}

		void append_immediates( form_builder& out )
		{
			out.add( "vadd.u32.u32.u32", "%d, 0x100000001, %b.h1", out.packed,
			    []( const input& v ) { return 1 + ( ( v.b >> 16 ) & 0xffff ); } );
			out.add( "vadd.u32.u32.u32", "%d.h1, %a, 65536, 0x89abcdef", out.packed,
			    []( const input& v ) { return ( v.a << 16 ) | 0xcdef; } );
			out.add( "vsub.s32.s32.u32", "%d, %a.b2, -1", out.packed,
			    []( const input& v ) { return part_value( v.a, 2, true ) + 1; } );
			out.add( "vabsdiff.u32.s32.s32", "%d, -2147483648, %b", out.packed,
			    []( const input& v )
			    { return signed_word( v.b ) - word_low( true ); } );
			out.add( "vmin.u32.u32.s32", "%d, 0xffffffff80000000, %b", out.packed,
			    []( const input& v )
			    {
				    return std::min<std::int64_t>(
				        2147483648ll, signed_word( v.b ) );
			    } );
			out.add( "vmax.s32.s32.s32", "%d, %a, 0x80000001", out.packed,
			    []( const input& v )
			    { return std::max<std::int64_t>( signed_word( v.a ), -2147483647 ); } );
			out.add( "vshl.u32.u32.u32.wrap", "%d, %a, 0x100000021", out.shifts,
			    []( const input& v ) { return v.a << 1; } );
			out.add( "vshr.s32.s32.u32.clamp", "%d, %a, WARP_SZ", out.shifts,
			    []( const input& v ) { return signed_word( v.a ) >> 32; } );
			out.add( "vset.s32.u32.le.add", "%d, %a, 0xffff, -1", out.packed,
			    []( const input& v ) { return ( signed_word( v.a ) <= 65535 ) - 1; } );

			// -3 and -5 are immediate values, not negations of the product or c.
			out.add( "vmad.s32.u32.u32.po.sat.shr7", "%d, -3, %b, -5", out.packed,
			    []( const input& v )
			    {
				    return multiply_add_video( { .destination_signed = true,
				                                   .plus_one = true,
				                                   .saturate = true,
				                                   .shift = 7 },
				        { 0xfffffffdu, v.b, 0xfffffffbu } );
			    } );
			out.add( "vmad.u32.u32.u32.sat", "%d, %a, 0x80000000, -%c", out.packed,
			    []( const input& v )
			    {
				    return multiply_add_video(
				        { .saturate = true, .negate_addend = true },
				        { v.a, 0x80000000u, v.c } );
			    } );
			out.add( "vmad.u32.u32.u32.sat.shr15", "%d, 0xffffffff, %b, 0x100000003",
			    out.packed,
			    []( const input& v )
			    {
				    return multiply_add_video( { .saturate = true, .shift = 15 },
				        { 0xffffffffu, v.b, 3 } );
			    } );
		}

		void append_simd_selectors( form_builder& out )
		{
			unsigned rotation = 0;
			for ( const unsigned lanes : { 2u, 4u } )
			{
				// The full-width matrix already covers unadorned operands.
				const auto selected = [ & ]( simd_spelling spelling, bool partial )
				{
					const unsigned seed = rotation++;
					spelling.explicit_mask = partial || seed % 3 == 1;
					spelling.explicit_left = seed % 2 == 1;
					spelling.explicit_right = seed % 4 != 0;
					if ( !spelling.explicit_mask && !spelling.explicit_right )
					{
						return;
					}
					if ( partial )
					{
						spelling.mask
						    = 1u + ( seed * 7u ) % ( spelling.mask - 1u );
					}
					if ( seed % 4 == 3 )
					{
						for ( unsigned lane = 0; lane < lanes; ++lane )
						{
							spelling.left[ lane ]
							    = ( seed + 3 * lane ) % ( 2 * lanes );
							spelling.right[ lane ]
							    = ( seed * 5 + lane ) % ( 2 * lanes );
						}
					}
					out.simd( spelling );
				};
				for ( const auto kind : simd_kinds )
				{
					for ( unsigned types = 0; types < 8; ++types )
					{
						selected( full_width( kind, lanes, types ),
						    types % 3 == 2 );
					}
					for ( const unsigned types : { 0u, 7u, 3u, 5u } )
					{
						auto spelling = full_width( kind, lanes, types );
						spelling.saturate = true;
						selected( spelling, types == 3 );
					}
					for ( const unsigned types : { 0u, 7u, 2u } )
					{
						auto spelling = full_width( kind, lanes, types );
						spelling.accumulate = true;
						selected( spelling, types == 2 );
					}
				}
				for ( unsigned relation = 0; relation < relation_names.size();
				    ++relation )
				{
					for ( const unsigned types :
					    { relation % 2 == 0 ? 0u : 3u, 1u + relation % 2 } )
					{
						auto spelling = full_width(
						    video_kind::compare, lanes, types );
						spelling.relation = relation;
						selected( spelling, relation == 4 );
					}
				}
				for ( const unsigned types : { 0u, 3u, 2u } )
				{
					auto spelling
					    = full_width( video_kind::compare, lanes, types );
					spelling.relation = types;
					spelling.accumulate = true;
					selected( spelling, types == 2 );
				}

				// On hardware, vset merges unselected lanes from c, not b.
				auto compare = full_width( video_kind::compare, lanes, 2 );
				compare.relation = 2; // lt
				compare.explicit_mask = compare.explicit_left
				    = compare.explicit_right = true;
				for ( unsigned lane = 0; lane < lanes; ++lane )
				{
					compare.left[ lane ] = 2 * lanes - 1;
					compare.right[ lane ] = lanes - 1 - lane;
				}
				while ( --compare.mask != 0 )
				{
					out.simd( compare );
				}
			}
		}
	}

	std::vector<form> video_forms()
	{
		std::vector<form> result;
		form_builder out{ result };
		append_word_matrix( out );
		append_simd_matrix( out );
		append_scalar_selectors( out );
		append_multiply_add_selectors( out );
		append_immediates( out );
		append_simd_selectors( out );
		return result;
	}
}
