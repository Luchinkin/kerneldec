#include "families.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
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
		enum class relation
		{
			equal,
			not_equal,
			less,
			less_equal,
			greater,
			greater_equal,
		};

		struct relation_spelling
		{
			std::string_view name;
			relation kind{};
			bool unsigned_only{};
		};

		constexpr std::array relations{ relation_spelling{ "eq", relation::equal },
		    relation_spelling{ "ne", relation::not_equal },
		    relation_spelling{ "lt", relation::less },
		    relation_spelling{ "le", relation::less_equal },
		    relation_spelling{ "gt", relation::greater },
		    relation_spelling{ "ge", relation::greater_equal },
		    relation_spelling{ "lo", relation::less, true },
		    relation_spelling{ "ls", relation::less_equal, true },
		    relation_spelling{ "hi", relation::greater, true },
		    relation_spelling{ "hs", relation::greater_equal, true } };

		constexpr std::array<std::string_view, 14> float_relations{ "eq", "ne", "lt", "le",
		    "gt", "ge", "equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan" };

		constexpr std::array<std::uint64_t, 13> single_values{ 0x00000000, 0x80000000,
		    0x3f800000, 0xbf800000, 0x00000001, 0x807fffff, 0x00800000, 0x7f7fffff,
		    0x7f800000, 0xff800000, 0x7fc00000, 0xff800001, 0x3f800001 };
		constexpr std::array<std::uint64_t, 13> double_values{ 0x0000000000000000,
		    0x8000000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x0000000000000001,
		    0x800fffffffffffff, 0x0010000000000000, 0x7fefffffffffffff, 0x7ff0000000000000,
		    0xfff0000000000000, 0x7ff8000000000000, 0xfff0000000000001,
		    0x36a0000000000000 };
		constexpr std::array<std::uint64_t, 9> single_predicate_values{ 0x00000000,
		    0x80000000, 0x3f800000, 0xbf800000, 0x00000001, 0x807fffff, 0x7f800000,
		    0xff800000, 0x7fc00000 };
		constexpr std::array<std::uint64_t, 9> double_predicate_values{ 0x0000000000000000,
		    0x8000000000000000, 0x3ff0000000000000, 0xbff0000000000000, 0x0000000000000001,
		    0x800fffffffffffff, 0x7ff0000000000000, 0xfff0000000000000,
		    0x7ff8000000000000 };
		constexpr std::array<std::pair<std::uint64_t, std::uint64_t>, 3> selected_values{
		    std::pair{ 0x7ff0000000000001ull, 0xfff8000000000000ull },
		    std::pair{ 0x0123456789abcdefull, 0xfedcba9876543210ull },
		    std::pair{ 0x000000007fa00001ull, 0x00000000ff800001ull } };

		using comparator = std::function<bool( std::uint64_t a, std::uint64_t b )>;

		bool integer_holds(
		    relation kind, unsigned bits, bool is_signed, std::uint64_t a, std::uint64_t b )
		{
			a &= mask( bits );
			b &= mask( bits );
			const auto sign = is_signed ? std::uint64_t{ 1 } << ( bits - 1 ) : 0;
			const bool less = ( a ^ sign ) < ( b ^ sign );
			switch ( kind )
			{
			case relation::equal:
				return a == b;
			case relation::not_equal:
				return a != b;
			case relation::less:
				return less;
			case relation::less_equal:
				return less || a == b;
			case relation::greater:
				return !less && a != b;
			case relation::greater_equal:
				return !less;
			}
			std::unreachable();
		}

		double float_value( std::uint64_t bits, unsigned width, bool flush )
		{
			if ( width == 64 )
			{
				return std::bit_cast<double>( bits );
			}
			auto single = static_cast<std::uint32_t>( bits );
			if ( flush && ( single & 0x7f800000u ) == 0 )
			{
				single &= 0x80000000u;
			}
			return std::bit_cast<float>( single );
		}

		// PTX ISA 9.7.7.2: ordered relations are false and unordered relations true when
		// either operand is NaN; num and nan test for the absence or presence of NaN.
		bool float_holds( std::string_view name, double a, double b )
		{
			const bool unordered = std::isnan( a ) || std::isnan( b );
			if ( name == "num" )
			{
				return !unordered;
			}
			if ( name == "nan" )
			{
				return unordered;
			}
			if ( unordered )
			{
				return name.ends_with( 'u' );
			}
			const auto base = name.substr( 0, 2 );
			if ( base == "eq" )
			{
				return a == b;
			}
			if ( base == "ne" )
			{
				return a != b;
			}
			if ( base == "lt" )
			{
				return a < b;
			}
			if ( base == "le" )
			{
				return a <= b;
			}
			if ( base == "gt" )
			{
				return a > b;
			}
			return a >= b;
		}

		comparator make_comparator( std::string_view name, const scalar& type, bool flush )
		{
			if ( type.name.front() == 'f' )
			{
				return [ name, bits = type.bits, flush ](
				           std::uint64_t a, std::uint64_t b )
				{
					return float_holds( name, float_value( a, bits, flush ),
					    float_value( b, bits, flush ) );
				};
			}
			const auto found
			    = std::ranges::find( relations, name, &relation_spelling::name );
			return [ kind = found->kind, bits = type.bits, is_signed = type.is_signed ](
			           std::uint64_t a, std::uint64_t b )
			{ return integer_holds( kind, bits, is_signed, a, b ); };
		}

		bool combine( std::string_view operation, bool value, bool predicate )
		{
			if ( operation == "and" )
			{
				return value && predicate;
			}
			if ( operation == "or" )
			{
				return value || predicate;
			}
			if ( operation == "xor" )
			{
				return value != predicate;
			}
			return value;
		}

		struct combination
		{
			std::string_view operation;
			bool negated{};
		};

		std::string spelling( std::string_view base, std::string_view relation_name,
		    combination with, bool flush, std::string_view types )
		{
			std::string result
			    = std::string( base ) + "." + std::string( relation_name );
			if ( !with.operation.empty() )
			{
				result += "." + std::string( with.operation );
			}
			if ( flush )
			{
				result += ".ftz";
			}
			return result + "." + std::string( types );
		}

		std::string predicate_operand( combination with, std::string_view predicate )
		{
			if ( with.operation.empty() )
			{
				return {};
			}
			return std::string( with.negated ? ", !" : ", " )
			    + std::string( predicate );
		}

		bool predicate_value( combination with, const input& values )
		{
			return ( ( values.c & 1 ) != 0 ) != with.negated;
		}

		std::vector<input> with_predicates( std::span<const std::uint64_t> values )
		{
			std::vector<input> result;
			result.reserve( values.size() * values.size() * 4 );
			for ( const auto a : values )
			{
				for ( const auto b : values )
				{
					for ( const std::uint64_t c : { 0u, 1u } )
					{
						result.push_back( { a, b, c, 0 } );
						result.push_back( { a, b, c, 1 } );
					}
				}
			}
			return result;
		}

		std::vector<input> condition_inputs( std::span<const std::uint64_t> conditions )
		{
			std::vector<input> result;
			for ( const auto c : conditions )
			{
				for ( const auto& [ a, b ] : selected_values )
				{
					result.push_back( { a, b, c, 0 } );
					result.push_back( { a, b, c, 1 } );
				}
			}
			return result;
		}

		std::span<const std::uint64_t> float_values( unsigned bits, bool with_predicate )
		{
			if ( bits == 64 )
			{
				return with_predicate
				    ? std::span<const std::uint64_t>( double_predicate_values )
				    : std::span<const std::uint64_t>( double_values );
			}
			return with_predicate
			    ? std::span<const std::uint64_t>( single_predicate_values )
			    : std::span<const std::uint64_t>( single_values );
		}

		std::vector<input> operand_boundaries( const scalar& type, bool with_predicate )
		{
			if ( type.name.front() == 'f' )
			{
				const auto values = float_values( type.bits, with_predicate );
				return with_predicate ? with_predicates( values )
				                      : boundary_inputs( values, values );
			}
			if ( with_predicate )
			{
				return with_predicates( boundary_values( type.bits, type.bits ) );
			}
			return standard_boundaries( type.bits );
		}

		std::vector<input> comparison_inputs( const form& item, combination with )
		{
			static constexpr std::string_view exhaustive[]{ "setp.le.and.f64",
			    "setp.lt.and.f32", "setp.ltu.or.f32", "setp.nan.xor.ftz.f32",
			    "setp.equ.and.f64", "setp.num.or.f64", "setp.ge.xor.f64",
			    "setp.lt.and.s32", "setp.hi.or.u16", "setp.ne.xor.b64",
			    "setp.ge.and.u64", "setp.le.xor.s16", "set.lt.u32.f32",
			    "set.ltu.s32.f32", "set.nan.f32.f32", "set.eq.ftz.f32.f32",
			    "set.ge.u32.f64", "set.num.f32.f64", "set.lt.s32.s16", "set.hi.f32.u64",
			    "set.ne.u32.b32", "set.lt.and.f32.f32", "set.gtu.or.u32.f64",
			    "set.eq.xor.s32.u32", "set.le.and.ftz.s32.f32", "set.lt.f16.f32",
			    "set.ltu.ftz.f16.f32", "set.ge.and.bf16.f32", "set.neu.f16.f64",
			    "set.gt.bf16.f64", "set.lt.f16.u32", "set.ge.bf16.u32",
			    "set.le.f16.s16", "set.ne.bf16.s16", "set.eq.f16.b32" };
			const auto& type = item.type;
			const bool combined = !with.operation.empty();
			if ( ( !combined && item.destination_bits == 1 )
			    || std::ranges::contains( exhaustive, item.spelling ) )
			{
				if ( item.destination_bits == 16 && type.name == "f64" )
				{
					auto values = double_values;
					values.back() = 0x3ff0000000000001;
					return boundary_inputs( values, values );
				}
				return operand_boundaries(
				    type, combined && item.destination_bits != 16 );
			}

			std::vector<input> result;
			const bool floating = type.name.front() == 'f';
			result.reserve( ( floating ? 12u : 6u ) * ( combined ? 4u : 2u ) );
			const auto pair = [ & ]( std::uint64_t a, std::uint64_t b )
			{
				for ( unsigned c = 0; c <= static_cast<unsigned>( combined ); ++c )
				{
					result.push_back( { a, b, c, 0 } );
					result.push_back( { a, b, c, 1 } );
				}
			};
			if ( floating )
			{
				const auto v = float_values( type.bits, false );
				pair( v[ 0 ], v[ 1 ] ); // +0, -0
				pair( v[ 2 ], v[ 2 ] );
				pair( v[ 2 ], v[ 3 ] );
				pair( v[ 3 ], v[ 2 ] );
				pair( v[ 4 ], 0 ); // positive and negative subnormals vs zero
				pair( 0, v[ 5 ] );
				pair( v[ 5 ], v[ 4 ] );
				pair( v[ 6 ], v[ 4 ] );
				pair( v[ 9 ], v[ 8 ] );
				pair( v[ 10 ], v[ 2 ] ); // quiet and signaling NaNs on either side
				pair( v[ 2 ], v[ 11 ] );
				pair( v[ 11 ], v[ 10 ] );
			}
			else
			{
				const auto sign = std::uint64_t{ 1 } << ( type.bits - 1 );
				pair( 0, 0 );
				pair( 0, 1 );
				pair( sign, sign - 1 );
				pair( sign - 1, sign );
				pair( mask( type.bits ), 0 );
				pair( mask( type.bits ), mask( type.bits ) );
			}
			return result;
		}

		std::uint64_t single_literal( double value )
		{
			return std::bit_cast<std::uint32_t>( static_cast<float>( value ) );
		}

		form predicate_form( std::string instruction_spelling, const scalar& type,
		    std::string operands, comparator compare, combination with )
		{
			auto item
			    = make_form( std::move( instruction_spelling ), type, operands, 1 );
			item.boundaries = comparison_inputs( item, with );
			item.reference = lane_reference(
			    [ compare = std::move( compare ), with ](
			        const form&, const input& values, std::size_t ) -> std::uint64_t
			    {
				    return combine( with.operation, compare( values.a, values.b ),
				        predicate_value( with, values ) );
			    } );
			return item;
		}

		// ptxas 13.5 miscompiles some predicated forms: it crashes on setp with a sink first
		// destination, and a disabled set with an .f32 destination or 16-bit source still
		// rewrites its destination. These forms branch around the unguarded instruction.
		void write_branch_guarded_body( const form& item, std::ostream& out )
		{
			out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n"
			    << "\tbra execute;\npositive:\n\t@!%guard bra done;\n\tbra execute;\n"
			    << "negative:\n\t@%guard bra done;\nexecute:\n\t" << item.instruction
			    << '\n';
			write_result( out, item );
		}

		void write_pair_result( std::ostream& out )
		{
			out << "done:\n\tselp.u64 %value, 1, 0, %d;\n\tselp.u64 %flag, 2, 0, %q;\n"
			    << "\tor.b64 %value, %value, %flag;\n\tst.global.u64 [%out], %value;\n";
		}

		form pair_form( std::string instruction_spelling, const scalar& type,
		    comparator compare, combination with )
		{
			auto item = make_form( instruction_spelling, type,
			    "%d|%q, %a, %b" + predicate_operand( with, "%condition" ), 1 );
			item.declarations = "\t.reg .pred %q;\n\t.reg .b64 %flag;\n";
			item.boundaries = operand_boundaries( type, !with.operation.empty() );
			item.body = []( const form& written, std::ostream& out )
			{
				out << "\tmov.pred %q, 1;\n";
				write_dispatch( out, written.instruction );
				write_pair_result( out );
			};
			item.reference
			    = [ compare = std::move( compare ), with ]( const form&,
			          std::span<const input> launch_inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				if ( !is_active( values, guard_mode ) )
				{
					return 2;
				}
				const bool holds = compare( values.a, values.b );
				const bool predicate = predicate_value( with, values );
				return ( combine( with.operation, holds, predicate ) ? 1u : 0u )
				    | ( combine( with.operation, !holds, predicate ) ? 2u : 0u );
			};
			return item;
		}

		// The combining predicate is the complement destination itself, so it must be read
		// before either destination is written.
		form aliased_pair_form()
		{
			const auto type = make_scalar( 'f', 32 );
			auto item = make_form( "setp.ltu.xor.f32", type, "%d|%q, %a, %b, !%q", 1 );
			item.declarations = "\t.reg .pred %q;\n\t.reg .b64 %flag;\n";
			item.boundaries = operand_boundaries( type, true );
			item.body = []( const form& written, std::ostream& out )
			{
				out << "\tmov.pred %d, %condition;\n\tnot.pred %q, %condition;\n";
				write_dispatch( out, written.instruction );
				write_pair_result( out );
			};
			item.reference
			    = [ compare = make_comparator( "ltu", type, false ) ]( const form&,
			          std::span<const input> launch_inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				const bool predicate = ( values.c & 1 ) != 0;
				if ( !is_active( values, guard_mode ) )
				{
					return predicate ? 1u : 2u;
				}
				const bool holds = compare( values.a, values.b );
				return ( holds != predicate ? 1u : 0u )
				    | ( !holds != predicate ? 2u : 0u );
			};
			return item;
		}

		form set_form( std::string_view relation_name, combination with, bool flush,
		    std::string_view destination, const scalar& type )
		{
			const auto types = std::string( destination ) + "." + type.name;
			const bool half = destination.ends_with( "16" );
			auto item = make_form( spelling( "set", relation_name, with, flush, types ),
			    type, "%d, %a, %b" + predicate_operand( with, "%condition" ),
			    half ? 16 : 32 );
			item.boundaries = comparison_inputs( item, with );
			if ( half || destination == "f32" || type.bits == 16 )
			{
				item.body = write_branch_guarded_body;
			}
			if ( destination == "bf16" )
			{
				item.target = 90;
			}
			const std::uint64_t true_value = destination == "bf16" ? 0x3f80u
			    : destination == "f16"                             ? 0x3c00u
			    : destination == "f32"                             ? 0x3f800000u
			                                                       : 0xffffffffu;
			item.reference = lane_reference(
			    [ compare = make_comparator( relation_name, type, flush ), with,
			        true_value ](
			        const form&, const input& values, std::size_t ) -> std::uint64_t
			    {
				    return combine( with.operation, compare( values.a, values.b ),
				               predicate_value( with, values ) )
				        ? true_value
				        : 0;
			    } );
			return item;
		}

		void write_sign_select_body( const form& item, std::ostream& out )
		{
			out << "\tcvt.u32.u64 %sel, %raw_c;\n";
			write_standard_body( item, out );
		}

		std::vector<std::uint64_t> sign_conditions( bool floating )
		{
			if ( floating )
			{
				return { single_values.begin(), single_values.end() };
			}
			auto values = boundary_values( 32, 32 );
			values.push_back( 0x80000001 );
			return values;
		}

		bool non_negative( std::uint64_t condition, bool floating, bool flush )
		{
			if ( floating )
			{
				return float_value( condition, 32, flush ) >= 0.0;
			}
			return ( condition & 0x80000000u ) == 0;
		}

		form sign_select_form( std::string instruction_spelling, const scalar& type,
		    std::string operands, bool floating, bool flush,
		    std::optional<std::uint64_t> literal_condition = {} )
		{
			auto item = make_form( std::move( instruction_spelling ), type, operands );
			if ( !literal_condition )
			{
				item.declarations = "\t.reg .b32 %sel;\n";
				item.body = write_sign_select_body;
			}
			item.boundaries = condition_inputs( sign_conditions( floating ) );
			item.reference = lane_reference(
			    [ floating, flush, literal_condition ](
			        const form&, const input& values, std::size_t ) -> std::uint64_t
			    {
				    return non_negative( literal_condition.value_or( values.c ),
				               floating, flush )
				        ? values.a
				        : values.b;
			    } );
			return item;
		}

		void add_comparisons( std::vector<form>& result, const scalar& type,
		    std::string_view name, bool flush )
		{
			for ( const std::string_view op : { "", "and", "or", "xor" } )
			{
				const combination predicate{ op,
				    op == "or" ? type.name == "f32"
				               : type.is_signed || type.name == "f64" };
				result.push_back( predicate_form(
				    spelling( "setp", name, predicate, flush, type.name ), type,
				    "%d, %a, %b" + predicate_operand( predicate, "%condition" ),
				    make_comparator( name, type, flush ), predicate ) );
				const combination with{ op, name == "lt" || name == "nan" };
				for ( const std::string_view destination :
				    { "u32", "s32", "f32", "f16", "bf16" } )
				{
					if ( flush && destination == "bf16" )
					{
						continue;
					}
					result.push_back(
					    set_form( name, with, flush, destination, type ) );
				}
			}
		}

		void add_sign_selects( std::vector<form>& result, const scalar& type )
		{
			for ( const auto& [ floating, flush ] : { std::pair{ false, false },
			          std::pair{ true, false }, std::pair{ true, true } } )
			{
				result.push_back(
				    sign_select_form( std::string( flush ? "slct.ftz." : "slct." )
				            + type.name + ( floating ? ".f32" : ".s32" ),
				        type, "%d, %a, %b, %sel", floating, flush ) );
			}
		}

		void add_integer_forms( std::vector<form>& result )
		{
			for ( const char kind : { 'b', 'u', 's' } )
			{
				for ( const unsigned bits : { 16u, 32u, 64u } )
				{
					const auto t = make_scalar( kind, bits );
					for ( const auto& relation_entry : relations )
					{
						const bool equality
						    = relation_entry.kind == relation::equal
						    || relation_entry.kind == relation::not_equal;
						if ( ( kind == 'b' && !equality )
						    || ( kind != 'u'
						        && relation_entry.unsigned_only ) )
						{
							continue;
						}
						add_comparisons(
						    result, t, relation_entry.name, false );
					}
					add_sign_selects( result, t );
					auto& item = result.emplace_back( make_form(
					    "selp." + t.name, t, "%d, %a, %b, %condition" ) );
					item.boundaries = standard_boundaries( item.type.bits );
					item.reference = lane_reference(
					    []( const form&, const input& values, std::size_t )
					    {
						    return ( values.c & 1 ) != 0 ? values.a
						                                 : values.b;
					    } );
				}
			}
		}

		void add_float_forms( std::vector<form>& result )
		{
			for ( const unsigned bits : { 32u, 64u } )
			{
				const auto type = make_scalar( 'f', bits );
				add_sign_selects( result, type );
				for ( const auto name : float_relations )
				{
					add_comparisons( result, type, name, false );
					if ( bits == 32 )
					{
						add_comparisons( result, type, name, true );
					}
				}
			}
		}

		void add_destination_forms( std::vector<form>& result )
		{
			const auto f32 = make_scalar( 'f', 32 );
			const auto f64 = make_scalar( 'f', 64 );
			const auto s32 = make_scalar( 's', 32 );
			const auto u64 = make_scalar( 'u', 64 );
			result.push_back( pair_form(
			    "setp.lt.f32", f32, make_comparator( "lt", f32, false ), {} ) );
			result.push_back( pair_form( "setp.neu.and.f64", f64,
			    make_comparator( "neu", f64, false ), { "and", false } ) );
			result.push_back( pair_form( "setp.geu.xor.ftz.f32", f32,
			    make_comparator( "geu", f32, true ), { "xor", true } ) );
			result.push_back( pair_form( "setp.lt.or.s32", s32,
			    make_comparator( "lt", s32, false ), { "or", false } ) );
			result.push_back( pair_form(
			    "setp.hs.u64", u64, make_comparator( "hs", u64, false ), {} ) );
			result.push_back( aliased_pair_form() );
			result.push_back( predicate_form( "setp.gt.f32", f32, "%d|_, %a, %b",
			    make_comparator( "gt", f32, false ), {} ) );
			const auto le = make_comparator( "le", f64, false );
			auto& sunk = result.emplace_back( predicate_form( "setp.le.and.f64", f64,
			    "_|%d, %a, %b, %condition", [ le ]( std::uint64_t a, std::uint64_t b )
			    { return !le( a, b ); }, { "and", false } ) );
			sunk.body = write_branch_guarded_body;
			result.push_back( predicate_form( "setp.lt.f32", f32, "%d|%d, %a, %b",
			    make_comparator( "lt", f32, false ), {} ) );
		}

		void add_literal_forms( std::vector<form>& result )
		{
			const auto f32 = make_scalar( 'f', 32 );
			const auto f64 = make_scalar( 'f', 64 );
			const auto right
			    = []( comparator compare, std::uint64_t literal ) -> comparator
			{
				return [ compare = std::move( compare ), literal ]( std::uint64_t a,
				           std::uint64_t ) { return compare( a, literal ); };
			};
			const auto left
			    = []( comparator compare, std::uint64_t literal ) -> comparator
			{
				return [ compare = std::move( compare ), literal ]( std::uint64_t,
				           std::uint64_t b ) { return compare( literal, b ); };
			};
			result.push_back( predicate_form( "setp.lt.f32", f32, "%d, %a, 0f3F800000",
			    right( make_comparator( "lt", f32, false ), 0x3f800000 ), {} ) );
			result.push_back(
			    predicate_form( "setp.eq.ftz.f32", f32, "%d, %a, 0f80000000",
			        right( make_comparator( "eq", f32, true ), 0x80000000 ), {} ) );
			result.push_back( predicate_form( "setp.le.f32", f32,
			    "%d, %a, 0d3FF0000010000000",
			    right( make_comparator( "le", f32, false ),
			        single_literal( std::bit_cast<double>( 0x3ff0000010000000ull ) ) ),
			    {} ) );
			result.push_back( predicate_form( "setp.gtu.f32", f32, "%d, %a, 1.5",
			    right( make_comparator( "gtu", f32, false ), single_literal( 1.5 ) ),
			    {} ) );
			result.push_back(
			    predicate_form( "setp.neu.f64", f64, "%d, %a, 0d0000000000000001",
			        right( make_comparator( "neu", f64, false ), 1 ), {} ) );
			result.push_back(
			    predicate_form( "setp.ge.f64", f64, "%d, %a, 0dFFF0000000000000",
			        right( make_comparator( "ge", f64, false ), 0xfff0000000000000 ),
			        {} ) );
			result.push_back( predicate_form( "setp.lt.f64", f64,
			    "%d, 0d3FF0000000000000, %b",
			    left( make_comparator( "lt", f64, false ), 0x3ff0000000000000 ), {} ) );
			result.push_back( predicate_form( "setp.ge.and.f64", f64, "%d, %a, %b, !0",
			    make_comparator( "ge", f64, false ), {} ) );
			const auto eq = make_comparator( "eq", f32, false );
			result.push_back( predicate_form( "setp.eq.xor.f32", f32, "%d, %a, %b, 1",
			    [ eq ]( std::uint64_t a, std::uint64_t b ) { return !eq( a, b ); },
			    {} ) );

			auto& literal = result.emplace_back(
			    make_form( "set.lt.u32.f32", f32, "%d, %a, 0f00000000", 32 ) );
			literal.boundaries = operand_boundaries( f32, false );
			literal.reference = lane_reference(
			    [ compare = make_comparator( "lt", f32, false ) ](
			        const form&, const input& values, std::size_t ) -> std::uint64_t
			    { return compare( values.a, 0 ) ? 0xffffffffu : 0; } );
		}

		void add_float_select_forms( std::vector<form>& result )
		{
			const auto f32 = make_scalar( 'f', 32 );
			const auto f64 = make_scalar( 'f', 64 );
			const auto add = [ & ]( const scalar& type, std::string operands,
			                     std::optional<std::uint64_t> when_true,
			                     std::optional<std::uint64_t> when_false )
			{
				auto& item = result.emplace_back(
				    make_form( "selp." + type.name, type, operands ) );
				const auto values = float_values( type.bits, false );
				item.boundaries = boundary_inputs( values, values );
				item.reference = lane_reference(
				    [ when_true, when_false ]( const form&, const input& values,
				        std::size_t ) -> std::uint64_t
				    {
					    return ( values.c & 1 ) != 0
					        ? when_true.value_or( values.a )
					        : when_false.value_or( values.b );
				    } );
			};
			add( f32, "%d, %a, %b, %condition", {}, {} );
			add( f64, "%d, %a, %b, %condition", {}, {} );
			add( f32, "%d, 0f7FA00001, %b, %condition", 0x7fa00001, {} );
			add( f32, "%d, %a, 1.1, %condition", {}, single_literal( 1.1 ) );
			add( f64, "%d, 0d36A0000000000000, 0dFFF0000000000000, %condition",
			    0x36a0000000000000, 0xfff0000000000000 );
		}

		void add_sign_select_literals( std::vector<form>& result )
		{
			const auto u32 = make_scalar( 'u', 32 );
			result.push_back( sign_select_form( "slct.u32.f32", u32,
			    "%d, %a, %b, 0f80000001", true, false, 0x80000001 ) );
			result.push_back( sign_select_form( "slct.ftz.u32.f32", u32,
			    "%d, %a, %b, 0f80000001", true, true, 0x80000001 ) );
			result.push_back( sign_select_form(
			    "slct.u32.s32", u32, "%d, %a, %b, -1", false, false, 0xffffffff ) );
		}
	}

	std::vector<form> compare_forms()
	{
		std::vector<form> result;
		add_integer_forms( result );
		add_float_forms( result );
		add_destination_forms( result );
		add_literal_forms( result );
		add_float_select_forms( result );
		add_sign_select_literals( result );
		return result;
	}
}
