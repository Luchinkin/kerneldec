#include <kerneldec/ptx/lift.hh>

#include "ptx/lift/context.hh"

#include <gtest/gtest.h>

#include <array>
#include <concepts>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <locale>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		constexpr std::string_view registers
		    = ".reg .pred %p; .reg .b32 %r, %s; .reg .b64 %rd, %sd;\n"
		      ".reg .b16 %h, %k; .reg .b8 %byte; .reg .f32 %f;\n"
		      ".reg .pred %q; .reg .u32 %u; .reg .s32 %si;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80",
		    std::string_view address = ".address_size 64" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target ) + "\n" + std::string( address )
			    + "\n.visible .entry kernel(.param .u32 n, .param .u64 ptr, .param .u8 "
			      "n8, .param .s16 n16) {\n"
			    + std::string( registers ) + std::string( body ) + "\n}";
		}

		void expect_error( const std::string& text, std::size_t offset,
		    std::string_view offending, std::string_view message )
		{
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			EXPECT_EQ( lifted.error().message, message );
			EXPECT_EQ( lifted.error().span.offset, offset );
			EXPECT_EQ( lifted.error().span.length, offending.size() );
			EXPECT_EQ(
			    text.substr( lifted.error().span.offset, lifted.error().span.length ),
			    offending );
		}

		void expect_body_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view target = "sm_80" )
		{
			const auto& characters
			    = std::use_facet<std::ctype<char>>( std::locale::classic() );
			const auto token_character = [ &characters ]( char value )
			{
				return characters.is( std::ctype_base::alnum, value )
				    || std::string_view( "_%$." ).contains( value );
			};
			auto offset = body.find( offending );
			while ( offset != std::string_view::npos )
			{
				const auto end = offset + offending.size();
				if ( ( offset == 0 || !token_character( body[ offset - 1 ] ) )
				    && ( end == body.size() || !token_character( body[ end ] ) ) )
				{
					break;
				}
				offset = body.find( offending, offset + 1 );
			}
			ASSERT_NE( offset, std::string_view::npos );
			const auto text = module_text( body, "9.5", target );
			expect_error( text, text.find( body ) + offset, offending, message );
		}

		std::expected<ir::module, diagnostic> lift_text( std::string_view text )
		{
			auto parsed = parse_module( text );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			return lift( *parsed );
		}

		std::string comparison_name( ir::comparison relation )
		{
			switch ( relation )
			{
			case ir::comparison::eq:
				return "eq";
			case ir::comparison::ne:
				return "ne";
			case ir::comparison::ult:
				return "ult";
			case ir::comparison::ule:
				return "ule";
			case ir::comparison::ugt:
				return "ugt";
			case ir::comparison::uge:
				return "uge";
			case ir::comparison::slt:
				return "slt";
			case ir::comparison::sle:
				return "sle";
			case ir::comparison::sgt:
				return "sgt";
			case ir::comparison::sge:
				return "sge";
			}
			std::unreachable();
		}

		std::vector<std::string> describe_expressions( const ir::kernel& kernel )
		{
			std::vector<std::string> descriptions;
			descriptions.reserve( kernel.expressions.size() );
			for ( const auto& expression : kernel.expressions )
			{
				const auto child = [ & ]( ir::expression_id id )
				{
					EXPECT_LT( id.index, descriptions.size() );
					return descriptions.at( id.index );
				};
				const auto child_type = [ & ]( ir::expression_id id )
				{
					EXPECT_LT( id.index, descriptions.size() );
					return kernel.expressions.at( id.index ).type;
				};
				const auto width
				    = std::to_string( ir::bit_count( expression.type ) );
				descriptions.push_back( std::visit(
				    [ & ]( const auto& op ) -> std::string
				    {
					    using T = std::decay_t<decltype( op )>;
					    if constexpr ( std::is_same_v<T, ir::variable_read> )
					    {
						    EXPECT_EQ( expression.type,
						        kernel.variables.at( op.variable.index ) );
						    return "r"
						        + std::to_string( op.variable.index );
					    }
					    else if constexpr ( std::is_same_v<T,
					                            ir::parameter_read> )
					    {
						    EXPECT_EQ( expression.type,
						        kernel.parameters.at( op.parameter.index )
						            .type );
						    return "param"
						        + std::to_string( op.parameter.index );
					    }
					    else if constexpr ( std::is_same_v<T,
					                            ir::parameter_load> )
					    {
						    EXPECT_TRUE(
						        kernel.parameters.at( op.parameter.index )
						            .aggregate() );
						    return "param" + width + "("
						        + std::to_string( op.parameter.index ) + "+"
						        + std::to_string( op.offset ) + ")";
					    }
					    else if constexpr ( std::is_same_v<T,
					                            ir::parameter_address> )
					    {
						    EXPECT_EQ( expression.type, ir::width::b64 );
						    EXPECT_LT( op.parameter.index,
						        kernel.parameters.size() );
						    return "address(param"
						        + std::to_string( op.parameter.index )
						        + ")";
					    }
					    else if constexpr ( std::is_same_v<T,
					                            ir::stack_allocate> )
					    {
						    EXPECT_EQ(
						        child_type( op.size ), expression.type );
						    return "alloca" + width + "(" + child( op.size )
						        + ")";
					    }
					    else if constexpr ( std::is_same_v<T, ir::constant> )
					    {
						    if ( expression.type != ir::width::b64 )
						    {
							    EXPECT_LT( op.value,
							        std::uint64_t{ 1 } << ir::bit_count(
							            expression.type ) );
						    }
						    return "c" + width + "("
						        + std::to_string( op.value ) + ")";
					    }
					    else if constexpr ( std::is_same_v<T,
					                            ir::builtin_read> )
					    {
						    EXPECT_EQ( expression.type, ir::width::b32 );
						    const std::array names{
						        "thread", "block_size", "block", "grid" };
						    const std::array dimensions{ "x", "y", "z" };
						    return std::string( names.at(
						               static_cast<unsigned>( op.kind ) ) )
						        + "."
						        + dimensions.at(
						            static_cast<unsigned>( op.component ) );
					    }
					    else if constexpr ( std::is_same_v<T, ir::zero_extend>
					        || std::is_same_v<T, ir::sign_extend>
					        || std::is_same_v<T, ir::truncate> )
					    {
						    const auto from
						        = ir::bit_count( child_type( op.value ) );
						    if constexpr ( std::is_same_v<T, ir::truncate> )
						    {
							    EXPECT_GT( from,
							        ir::bit_count( expression.type ) );
						    }
						    else
						    {
							    EXPECT_LT( from,
							        ir::bit_count( expression.type ) );
						    }
						    const auto name
						        = std::is_same_v<T, ir::truncate> ? "trunc"
						        : std::is_same_v<T, ir::sign_extend>
						        ? "sext"
						        : "zext";
						    return std::string( name ) + width + "("
						        + child( op.value ) + ")";
					    }
					    else if constexpr ( std::is_same_v<T, ir::bitwise_not> )
					    {
						    EXPECT_EQ(
						        expression.type, child_type( op.value ) );
						    return "not" + width + "(" + child( op.value )
						        + ")";
					    }
					    else if constexpr ( std::is_same_v<T, ir::select> )
					    {
						    EXPECT_EQ(
						        child_type( op.condition ), ir::width::b1 );
						    EXPECT_EQ( child_type( op.when_true ),
						        expression.type );
						    EXPECT_EQ( child_type( op.when_false ),
						        expression.type );
						    return "select" + width + "("
						        + child( op.condition ) + ","
						        + child( op.when_true ) + ","
						        + child( op.when_false ) + ")";
					    }
					    else if constexpr ( requires {
						                        op.left;
						                        op.right;
					                        } )
					    {
						    const auto operands = child_type( op.left );
						    EXPECT_EQ( operands, child_type( op.right ) );
						    std::string name;
						    if constexpr ( std::is_same_v<T, ir::compare> )
						    {
							    EXPECT_EQ(
							        expression.type, ir::width::b1 );
							    name = comparison_name( op.relation );
						    }
						    else
						    {
							    EXPECT_EQ( expression.type, operands );
							    if constexpr ( std::is_same_v<T,
							                       ir::add> )
							    {
								    name = "add";
							    }
							    else if constexpr ( std::is_same_v<T,
							                            ir::subtract> )
							    {
								    name = "sub";
							    }
							    else if constexpr ( std::is_same_v<T,
							                            ir::multiply> )
							    {
								    name = "mul";
							    }
							    else if constexpr (
							        std::is_same_v<T,
							            ir::multiply_high> )
							    {
								    EXPECT_TRUE(
								        operands == ir::width::b16
								        || operands
								            == ir::width::b32
								        || operands
								            == ir::width::b64 );
								    name = "mulhi";
							    }
							    else if constexpr (
							        std::is_same_v<T, ir::bitwise_and> )
							    {
								    name = "and";
							    }
							    else if constexpr (
							        std::is_same_v<T, ir::bitwise_or> )
							    {
								    name = "or";
							    }
							    else if constexpr (
							        std::is_same_v<T, ir::bitwise_xor> )
							    {
								    name = "xor";
							    }
						    }
						    return name
						        + std::to_string(
						            ir::bit_count( operands ) )
						        + "(" + child( op.left ) + ","
						        + child( op.right ) + ")";
					    }
					    else if constexpr ( requires { op.amount; } )
					    {
						    EXPECT_EQ(
						        child_type( op.value ), expression.type );
						    EXPECT_EQ(
						        child_type( op.amount ), ir::width::b32 );
						    const auto name
						        = std::is_same_v<T, ir::shift_left> ? "shl"
						        : std::is_same_v<T,
						              ir::shift_right_arithmetic>
						        ? "sar"
						        : "shr";
						    return std::string( name ) + width + "("
						        + child( op.value ) + ","
						        + child( op.amount ) + ")";
					    }
					    else if constexpr ( requires { op.space; } )
					    {
						    const bool parameter
						        = op.space == ir::address_space::param;
						    if ( !parameter )
						    {
							    EXPECT_EQ( op.space,
							        ir::address_space::global );
						    }
						    EXPECT_EQ(
						        child_type( op.address ), ir::width::b64 );
						    if constexpr ( !std::is_same_v<T, ir::load> )
						    {
							    EXPECT_EQ(
							        expression.type, ir::width::b64 );
						    }
						    const auto name = std::is_same_v<T, ir::load>
						        ? ( parameter ? "param_load" : "load" )
						        : std::is_same_v<T, ir::generic_to_space>
						        ? ( parameter ? "to_param" : "to_global" )
						        : ( parameter ? "param_to_generic"
						                      : "to_generic" );
						    return std::string( name ) + width + "("
						        + child( op.address ) + ")";
					    }
					    else
					    {
						    ADD_FAILURE() << "unexpected expression node";
						    return "?";
					    }
				    },
				    expression.operation ) );
			}
			return descriptions;
		}

		std::vector<std::string> describe( const ir::kernel& kernel )
		{
			const auto expressions = describe_expressions( kernel );
			std::vector<std::string> descriptions;
			for ( const auto& statement : kernel.statements )
			{
				auto description = std::visit(
				    [ & ]( const auto& operation ) -> std::string
				    {
					    using operation_type
					        = std::decay_t<decltype( operation )>;
					    if constexpr ( std::is_same_v<operation_type,
					                       ir::assign> )
					    {
						    EXPECT_EQ( kernel.variables.at(
						                   operation.destination.index ),
						        kernel.expressions
						            .at( operation.value.index )
						            .type );
						    return "r"
						        + std::to_string(
						            operation.destination.index )
						        + " = "
						        + expressions.at( operation.value.index );
					    }
					    else if constexpr ( std::is_same_v<operation_type,
					                            ir::store> )
					    {
						    EXPECT_EQ( operation.space,
						        ir::address_space::global );
						    EXPECT_EQ( kernel.expressions
						                   .at( operation.address.index )
						                   .type,
						        ir::width::b64 );
						    return "store("
						        + expressions.at( operation.address.index )
						        + ","
						        + expressions.at( operation.value.index )
						        + ")";
					    }
					    else if constexpr ( std::is_same_v<operation_type,
					                            ir::branch> )
					    {
						    return "branch L"
						        + std::to_string( operation.target.index );
					    }
					    else if constexpr ( std::is_same_v<operation_type,
					                            ir::label> )
					    {
						    EXPECT_FALSE( statement.guard );
						    return "L"
						        + std::to_string( operation.id.index );
					    }
					    else if constexpr ( std::is_same_v<operation_type,
					                            ir::return_statement> )
					    {
						    return "return";
					    }
					    else
					    {
						    ADD_FAILURE() << "unexpected statement node";
						    return "?";
					    }
				    },
				    statement.operation );
				if ( statement.guard )
				{
					EXPECT_EQ(
					    kernel.variables.at( statement.guard->predicate.index ),
					    ir::width::b1 );
					description
					    = std::string(
					          statement.guard->negated ? "unless r" : "if r" )
					    + std::to_string( statement.guard->predicate.index )
					    + ": " + description;
				}
				descriptions.push_back( std::move( description ) );
			}
			return descriptions;
		}

		TEST( Lift, AcceptsEveryTargetAtItsFirstSupportedVersionAndComputeSynonyms )
		{
			struct target_case
			{
				std::string_view version;
				std::string_view name;
			};
			constexpr target_case cases[] = {
			    { "2.3", "10" },
			    { "2.3", "11" },
			    { "2.3", "12" },
			    { "2.3", "13" },
			    { "2.3", "20" },
			    { "3.0", "30" },
			    { "3.1", "35" },
			    { "4.0", "32" },
			    { "4.0", "50" },
			    { "4.1", "37" },
			    { "4.1", "52" },
			    { "4.2", "53" },
			    { "5.0", "60" },
			    { "5.0", "61" },
			    { "5.0", "62" },
			    { "6.0", "70" },
			    { "6.1", "72" },
			    { "6.3", "75" },
			    { "7.0", "80" },
			    { "7.1", "86" },
			    { "7.4", "87" },
			    { "7.8", "89" },
			    { "7.8", "90" },
			    { "8.0", "90a" },
			    { "8.6", "100" },
			    { "8.6", "100a" },
			    { "8.6", "101" },
			    { "8.6", "101a" },
			    { "8.7", "120" },
			    { "8.7", "120a" },
			    { "8.8", "100f" },
			    { "8.8", "101f" },
			    { "8.8", "103" },
			    { "8.8", "103a" },
			    { "8.8", "103f" },
			    { "8.8", "120f" },
			    { "8.8", "121" },
			    { "8.8", "121a" },
			    { "8.8", "121f" },
			    { "9.0", "88" },
			    { "9.0", "110" },
			    { "9.0", "110a" },
			    { "9.0", "110f" },
			    { "9.4", "107" },
			    { "9.4", "107a" },
			    { "9.4", "107f" },
			};
			for ( const auto& item : cases )
			{
				for ( const std::string_view prefix : { "sm_", "compute_" } )
				{
					const auto target
					    = std::string( prefix ) + std::string( item.name );
					SCOPED_TRACE(
					    target + " at " + std::string( item.version ) );
					const auto lifted = lift_text(
					    module_text( "ret;", item.version, target ) );
					ASSERT_TRUE( lifted ) << lifted.error().message;
					EXPECT_EQ( describe( lifted->kernels.at( 0 ) ),
					    ( std::vector<std::string>{ "return" } ) );
				}
			}
		}

		TEST( Lift, RejectsTargetsBeforeTheirIntroductionWithOriginalSpelling )
		{
			struct target_case
			{
				std::string_view version;
				std::string_view target;
				std::string_view introduced;
			};
			constexpr target_case cases[] = {
			    { "2.3", "sm_80", "7.0" },
			    { "7.8", "sm_90a", "8.0" },
			    { "8.7", "sm_100f", "8.8" },
			    { "9.3", "sm_107", "9.4" },
			    { "2.3", "sm_30", "3.0" },
			    { "3.0", "sm_35", "3.1" },
			    { "3.1", "sm_32", "4.0" },
			    { "3.1", "sm_50", "4.0" },
			    { "4.0", "sm_37", "4.1" },
			    { "4.0", "sm_52", "4.1" },
			    { "4.1", "sm_53", "4.2" },
			    { "4.2", "sm_60", "5.0" },
			    { "4.2", "sm_61", "5.0" },
			    { "4.2", "sm_62", "5.0" },
			    { "5.0", "sm_70", "6.0" },
			    { "6.0", "sm_72", "6.1" },
			    { "6.1", "sm_75", "6.3" },
			    { "7.0", "sm_86", "7.1" },
			    { "7.1", "sm_87", "7.4" },
			    { "7.4", "sm_89", "7.8" },
			    { "7.4", "sm_90", "7.8" },
			    { "8.5", "sm_100", "8.6" },
			    { "8.5", "sm_100a", "8.6" },
			    { "8.5", "sm_101", "8.6" },
			    { "8.5", "sm_101a", "8.6" },
			    { "8.6", "sm_120", "8.7" },
			    { "8.6", "sm_120a", "8.7" },
			    { "8.7", "sm_101f", "8.8" },
			    { "8.7", "sm_103", "8.8" },
			    { "8.7", "sm_103a", "8.8" },
			    { "8.7", "sm_103f", "8.8" },
			    { "8.7", "sm_120f", "8.8" },
			    { "8.7", "sm_121", "8.8" },
			    { "8.7", "sm_121a", "8.8" },
			    { "8.7", "sm_121f", "8.8" },
			    { "8.8", "sm_88", "9.0" },
			    { "8.8", "sm_110", "9.0" },
			    { "8.8", "sm_110a", "9.0" },
			    { "8.8", "sm_110f", "9.0" },
			    { "9.3", "sm_107a", "9.4" },
			    { "9.3", "sm_107f", "9.4" },
			};
			for ( const auto& item : cases )
			{
				for ( const bool compute : { false, true } )
				{
					const auto target = compute
					    ? "compute_" + std::string( item.target.substr( 3 ) )
					    : std::string( item.target );
					const auto text
					    = module_text( "ret;", item.version, target );
					expect_error( text, text.find( target ), target,
					    "target '" + target + "' requires PTX "
					        + std::string( item.introduced ) + " or newer" );
				}
			}
		}

		TEST( Lift, RejectsUnknownTargetsWithoutNumericOverflow )
		{
			for ( const std::string_view target : { "sm_999", "sm_80a", "sm_0",
			          "compute_80a", "sm_999999999999999999999999", "sm_080" } )
			{
				const auto text = module_text( "ret;", "9.5", target );
				expect_error( text, text.find( target ), target,
				    "unsupported target '" + std::string( target ) + "'" );
			}
		}

		TEST( Lift, AppliesSm101RenamesStartingAtVersionNine )
		{
			for ( const std::string_view suffix : { "", "a", "f" } )
			{
				for ( const std::string_view prefix : { "sm_", "compute_" } )
				{
					const auto target
					    = std::string( prefix ) + "101" + std::string( suffix );
					const auto accepted
					    = lift_text( module_text( "ret;", "8.8", target ) );
					ASSERT_TRUE( accepted ) << accepted.error().message;
					for ( const std::string_view version : { "9.0", "9.5" } )
					{
						const auto text
						    = module_text( "ret;", version, target );
						expect_error( text, text.find( target ), target,
						    "target '" + target + "' was renamed to 'sm_110"
						        + std::string( suffix ) + "' in PTX 9.0" );
					}
				}
			}
		}

		TEST( Lift, ChecksHeaderPolicyInSpecifiedOrder )
		{
			for ( const std::string_view version : { "9.6", "9.10", "10.0" } )
			{
				const auto text = module_text(
				    "ret;", version, "sm_999,debug", ".address_size 32" );
				expect_error( text, text.find( version ), version,
				    "PTX versions newer than 9.5 are unsupported" );
			}
			for ( const std::string_view version : { "1.4", "2.2" } )
			{
				const auto text = module_text(
				    "ret;", version, "sm_999,debug", ".address_size 32" );
				expect_error( text, text.find( version ), version,
				    "64-bit module addressing requires PTX 2.3 or newer" );
			}
			const auto unknown
			    = module_text( "ret;", "9.5", "sm_999,debug", ".address_size 32" );
			expect_error( unknown, unknown.find( "sm_999" ), "sm_999",
			    "unsupported target 'sm_999'" );
			const auto too_old
			    = module_text( "ret;", "2.3", "sm_80,debug", ".address_size 32" );
			expect_error( too_old, too_old.find( "sm_80" ), "sm_80",
			    "target 'sm_80' requires PTX 7.0 or newer" );
			const auto renamed
			    = module_text( "ret;", "9.0", "sm_101,debug", ".address_size 32" );
			expect_error( renamed, renamed.find( "sm_101" ), "sm_101",
			    "target 'sm_101' was renamed to 'sm_110' in PTX 9.0" );
			const auto options = module_text(
			    "ret;", "9.5", "sm_80,debug,map_f64_to_f32", ".address_size 32" );
			expect_error( options, options.find( "map_f64_to_f32" ), "map_f64_to_f32",
			    "'map_f64_to_f32' is only valid for sm_1x targets, which ptxas no "
			    "longer "
			    "supports" );
			const auto unknown_option
			    = module_text( "ret;", "9.5", "sm_80,future", ".address_size 32" );
			expect_error( unknown_option, unknown_option.find( "future" ), "future",
			    "unsupported target option 'future'" );
			const auto conflicting = module_text( "ret;", "9.5",
			    "sm_80,texmode_unified\n.target texmode_independent",
			    ".address_size 32" );
			expect_error( conflicting, conflicting.find( "texmode_independent" ),
			    "texmode_independent",
			    "conflicting texturing modes 'texmode_unified' and "
			    "'texmode_independent'" );
			const auto earlier = module_text(
			    "ret;", "9.5", "sm_999\n.target sm_80", ".address_size 32" );
			expect_error( earlier, earlier.find( "sm_999" ), "sm_999",
			    "unsupported target 'sm_999'" );
			constexpr std::string_view narrow_message
			    = "64-bit module addressing is required: ptxas no longer assembles "
			      "32-bit "
			      "addressing";
			const auto narrow = module_text(
			    "ret;", "9.5", "sm_80,debug,texmode_independent", ".address_size 32" );
			expect_error( narrow, narrow.find( "32" ), "32", narrow_message );
			const auto omitted = module_text( "ret;", "9.5", "sm_80", "" );
			expect_error( omitted, omitted.find( "sm_80" ), "sm_80", narrow_message );
		}

		TEST( Lift, GatesSourceAnnotationsAtTheirDirective )
		{
			const auto check = []( std::string_view feature, std::string_view module,
			                       std::string_view before, std::string_view since )
			{
				SCOPED_TRACE( feature );
				const auto source = [ & ]( std::string_view version )
				{
					return ".version " + std::string( version )
					    + "\n.target sm_80\n.address_size 64\n"
					    + std::string( module );
				};
				const auto old = source( before );
				expect_error( old, old.find( feature ), feature,
				    std::string( feature ) + " requires PTX " + std::string( since )
				        + " or newer" );
				const auto accepted = lift_text( source( since ) );
				ASSERT_TRUE( accepted ) << accepted.error().message;
			};
			check( ".language",
			    ".visible .entry k() .language \"cuda c++\", 0x7 { ret; }", "9.2",
			    "9.3" );
			check( ".loc_intermediate",
			    ".visible .entry k() {\n.loc 1 2 3\n.loc_intermediate 2 4 0\nret;\n}\n"
			    ".file 1 \"a.cu\"\n.file 2 \"b.ir\"\n",
			    "9.3", "9.4" );
			check( ".nv_intermediate_source_section",
			    ".visible .entry k() { ret; }\n.file 2 \"b.ir\"\n"
			    ".nv_intermediate_source_section {\n.code_block {\n"
			    ".ir_name: \"TileIR\"\n.sourceFileName: 2\n.source_begin\n"
			    "#foo\n.source_end\n}\n}\n",
			    "9.3", "9.4" );
		}

		TEST( Lift, CompilesForTheLastOfSeveralTargetDirectives )
		{
			const auto later = lift_text( module_text( "mov.u32 %r, %clusterid.x;",
			    "9.5", "sm_80, texmode_unified\n.target debug\n.target sm_90" ) );
			ASSERT_TRUE( later ) << later.error().message;
			const auto earlier = module_text(
			    "mov.u32 %r, %clusterid.x;", "9.5", "sm_90\n.target sm_80" );
			const auto lifted = lift_text( earlier );
			ASSERT_FALSE( lifted );
			EXPECT_NE( lifted.error().message.find( "sm_90" ), std::string::npos )
			    << lifted.error().message;
		}

		void expect_shape( std::string_view body, std::vector<std::string> expected )
		{
			SCOPED_TRACE( body );
			const auto lifted = lift_text( module_text( body ) );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			EXPECT_EQ( describe( lifted->kernels.at( 0 ) ), expected );
		}

		TEST( Lift, RejectsIllegalInstructionTypesBeforeOperands )
		{
			struct type_case
			{
				std::string_view opcode;
				std::string_view operands;
				std::string_view type;
			};
			constexpr type_case cases[]{
			    { "add.ftz.bf16", "%h, %h, 0", "bf16" },
			    { "sub.b32", "%r, %s, 0", "b32" },
			    { "mul.lo.b32", "%r, %s, 0", "b32" },
			    { "mul.hi.pred", "%p, %p, 0", "pred" },
			    { "mul.wide.u64", "%rd, %sd, 0", "u64" },
			    { "mad.wide.s64", "%rd, %sd, 0, 0", "s64" },
			    { "mad.lo.b16", "%h, %k, 0, 0", "b16" },
			    { "mad.hi.f32", "%r, %s, 0, 0", "f32" },
			    { "min.b32", "%r, %s, 0", "b32" },
			    { "max.u8", "%byte, 0, 0", "u8" },
			    { "neg.u32", "%r, %s", "u32" },
			    { "abs.u64", "%rd, %sd", "u64" },
			    { "and.u32", "%r, %s, 0", "u32" },
			    { "or.s16", "%h, %k, 0", "s16" },
			    { "xor.u64", "%rd, %sd, 0", "u64" },
			    { "not.s32", "%r, %s", "s32" },
			    { "shl.u32", "%r, %s, 0", "u32" },
			    { "shr.pred", "%p, %p, 0", "pred" },
			    { "setp.lt.b32", "%p, %r, 0", "b32" },
			    { "setp.lo.s32", "%p, %r, 0", "s32" },
			    { "setp.eq.pred", "%p, %q, 0", "pred" },
			    { "selp.pred", "%p, %q, %p, %p", "pred" },
			    { "mov.u8", "%byte, 0", "u8" },
			    { "mov.u64", "%rd, %tid.x", "u64" },
			    { "cvt.u32.b32", "%r, %s", "b32" },
			    { "ld.global.f16", "%h, [%rd]", "f16" },
			    { "ld.global.nc.pred", "%p, [%rd]", "pred" },
			    { "ld.param.v4.u64", "{%rd, %sd, %rd, %sd}, [n]", "u64" },
			    { "st.local.v4.u64", "[%rd], {%rd, %sd, %rd, %sd}", "u64" },
			    { "cvta.global.u32", "%r, %s", "u32" },
			    { "cvta.to.global.b64", "%rd, %sd", "b64" },
			};
			for ( const auto& item : cases )
			{
				const auto body = std::string( item.opcode ) + " "
				    + std::string( item.operands ) + ";";
				expect_body_error( body, item.opcode,
				    "'" + std::string( item.opcode ) + "' does not support type ."
				        + std::string( item.type ) );
			}
		}

		TEST( Lift, ReportsEveryOperandRoleAtItsExactSpan )
		{
			struct role_case
			{
				std::string_view body;
				std::string_view offending;
				std::string_view message;
			};
			constexpr role_case cases[]{
			    { "add.u32 %rd, %p, 1;", "%rd",
			        "expected a 32-bit integer or bit-size register" },
			    { "add.u32 %r, %rd, 1;", "%rd",
			        "expected a 32-bit integer or bit-size register" },
			    { "sub.s32 %r, %s, %rd;", "%rd",
			        "expected a 32-bit integer or bit-size register" },
			    { "add.u32 %f, %s, 0;", "%f",
			        "expected a 32-bit integer or bit-size register" },
			    { "mov.pred %r, 0;", "%r", "expected a .pred register" },
			    { "mov.pred %p, %r;", "%r", "expected a .pred register" },
			    { "not.pred %p, %r;", "%r", "expected a .pred register" },
			    { "and.pred %p, %q, %r;", "%r", "expected a .pred register" },
			    { "mul.wide.s16 %h, %k, 0;", "%h",
			        "expected a 32-bit integer or bit-size register" },
			    { "mul.wide.u32 %r, %s, 1;", "%r",
			        "expected a 64-bit integer or bit-size register" },
			    { "mul.wide.u32 %rd, %sd, 1;", "%sd",
			        "expected a 32-bit integer or bit-size register" },
			    { "mad.wide.u32 %rd, %r, %s, %h;", "%h",
			        "expected a 64-bit integer or bit-size register" },
			    { "mad.lo.s32 %r, %s, 1, %rd;", "%rd",
			        "expected a 32-bit integer or bit-size register" },
			    { "neg.s16 %h, %r;", "%r",
			        "expected a 16-bit integer or bit-size register" },
			    { "shl.b64 %rd, %sd, %h;", "%h",
			        "expected a 32-bit integer or bit-size register" },
			    { "shr.s16 %h, %k, %rd;", "%rd",
			        "expected a 32-bit integer or bit-size register" },
			    { "setp.eq.u32 %r, %s, 1;", "%r", "expected a .pred register" },
			    { "setp.lt.s64 %p, %rd, %r;", "%r",
			        "expected a 64-bit integer or bit-size register" },
			    { "selp.b32 %r, %s, 1, %rd;", "%rd", "expected a .pred register" },
			    { "selp.u32 %r, %s, %rd, %p;", "%rd",
			        "expected a 32-bit integer or bit-size register" },
			    { "ld.global.s16 %byte, [%rd];", "%byte",
			        "expected an integer or bit-size register of at least 16 bits" },
			    { "ld.global.u32 %f, [%rd];", "%f",
			        "expected an integer or bit-size register of at least 32 bits" },
			    { "ld.global.u64 %r, [%rd];", "%r",
			        "expected an integer or bit-size register of at least 64 bits" },
			    { "ld.param.u32 %p, [n];", "%p",
			        "expected an integer or bit-size register of at least 32 bits" },
			    { "ld.global.u32 %s, [%r+4];", "%r",
			        "expected a 64-bit address register" },
			    { "st.global.u32 [%r], %p;", "%r",
			        "expected a 64-bit address register" },
			    { "st.global.u32 [%rd], %h;", "%h",
			        "expected an integer or bit-size register of at least 32 bits" },
			    { "st.global.u8 [%rd], %p;", "%p",
			        "expected an integer or bit-size register of at least 8 bits" },
			    { "cvt.u64.s8 %r, %s;", "%r",
			        "expected an integer or bit-size register of at least 64 bits" },
			    { "cvt.u32.s16 %r, %byte;", "%byte",
			        "expected an integer or bit-size register of at least 16 bits" },
			    { "cvt.s8.u32 %r, %f;", "%f",
			        "expected an integer or bit-size register of at least 32 bits" },
			    { "cvta.to.global.u64 %r, %rd;", "%r",
			        "expected a 64-bit address register" },
			    { "cvta.global.u64 %rd, %r;", "%r",
			        "expected a 64-bit address register" },
			    { "mov.s32 %rd, %nctaid.x;", "%rd",
			        "expected a 32-bit integer or bit-size register" },
			    { "@!%r ret;", "%r", "expected a .pred register" },
			};
			for ( const auto& item : cases )
			{
				SCOPED_TRACE( item.body );
				expect_body_error( item.body, item.offending, item.message );
			}
		}

		TEST( Lift, ChecksGuardTypeRequirementsAndOperandsInOrder )
		{
			expect_body_error(
			    "@%r add.f32 %p, %p, 0;", "%r", "expected a .pred register" );
			expect_body_error( "@%p ld.global.nc.f16 %p, [%r];", "ld.global.nc.f16",
			    "'ld.global.nc.f16' does not support type .f16", "sm_13" );
			const auto old
			    = module_text( "ld.global.nc.u32 %p, [%r];", "3.0", "sm_30" );
			expect_error( old, old.find( "ld.global.nc.u32" ), "ld.global.nc.u32",
			    "'ld.global.nc.u32' requires PTX 3.1 or newer" );
			expect_body_error( "ld.global.nc.u32 %p, [%r];", "ld.global.nc.u32",
			    "'ld.global.nc.u32' requires sm_32 or newer", "sm_30" );
			expect_body_error( "ld.global.u32 %p, [%r];", "%p",
			    "expected an integer or bit-size register of at least 32 bits" );
			for ( const std::string_view opcode :
			    { "cvta.to.global.u64", "cvta.global.u64" } )
			{
				expect_body_error( "@%p " + std::string( opcode ) + " %r, %p;",
				    opcode,
				    "'" + std::string( opcode ) + "' requires sm_20 or newer",
				    "sm_13" );
				const auto accepted = lift_text( module_text(
				    std::string( opcode ) + " %rd, %sd;", "2.3", "sm_20" ) );
				ASSERT_TRUE( accepted ) << accepted.error().message;
			}
			for ( const auto& pair :
			    { std::pair{ "3.1", "sm_35" }, { "4.0", "sm_32" } } )
			{
				const auto accepted = lift_text( module_text(
				    "ld.global.nc.u32 %r, [%rd];", pair.first, pair.second ) );
				ASSERT_TRUE( accepted ) << accepted.error().message;
				EXPECT_EQ( describe( accepted->kernels.front() ),
				    ( std::vector<std::string>{ "r1 = load32(r3)" } ) );
			}
		}

		struct width_case
		{
			unsigned bits;
			std::string_view reg;
			std::string_view value;
		};
		constexpr width_case widths[]{
		    { 8, "%byte", "r7" },
		    { 16, "%h", "r5" },
		    { 32, "%r", "r1" },
		    { 64, "%rd", "r3" },
		};

		std::string resize_description(
		    std::string value, unsigned from, unsigned to, bool signed_type )
		{
			if ( from == to )
			{
				return value;
			}
			return std::string( from > to ? "trunc"
			               : signed_type  ? "sext"
			                              : "zext" )
			    + std::to_string( to ) + "(" + value + ")";
		}

		TEST( Lift, LowersAllIntegerArithmeticWidthsSignednessAndMultiplyModes )
		{
			for ( const auto& width : widths )
			{
				if ( width.bits == 8 )
				{
					continue;
				}
				const auto w = std::to_string( width.bits );
				const auto r = std::string( width.value );
				const auto reg = std::string( width.reg );
				const auto one = "c" + w + "(1)";
				const auto zero = "c" + w + "(0)";
				for ( const std::string_view sign : { "u", "s" } )
				{
					const auto type = std::string( sign ) + w;
					for ( const auto& names :
					    { std::pair{ "add", "add" }, { "sub", "sub" } } )
					{
						expect_shape( std::string( names.first ) + "."
						        + type + " " + reg + ", " + reg + ", 1;",
						    { r + " = " + names.second + w + "(" + r + ","
						        + one + ")" } );
					}
					for ( const std::string_view mode : { "lo", "hi", "wide" } )
					{
						if ( mode == "wide" && width.bits == 64 )
						{
							continue;
						}
						const auto result_bits
						    = mode == "wide" ? width.bits * 2 : width.bits;
						const auto result_width
						    = std::to_string( result_bits );
						const auto destination = mode == "wide"
						    ? ( width.bits == 16 ? "%r" : "%rd" )
						    : width.reg;
						const auto destination_value = mode == "wide"
						    ? ( width.bits == 16 ? "r1" : "r3" )
						    : width.value;
						std::string product;
						if ( mode == "wide" )
						{
							product = "mul" + result_width + "("
							    + resize_description( r, width.bits,
							        result_bits, sign == "s" )
							    + ","
							    + resize_description( one, width.bits,
							        result_bits, sign == "s" )
							    + ")";
						}
						else
						{
							product
							    = std::string(
							          mode == "lo" ? "mul" : "mulhi" )
							    + w + "(" + r + "," + one + ")";
							if ( mode == "hi" && sign == "s" )
							{
								product = "sub" + w + "(sub" + w
								    + "(" + product + ",select" + w
								    + "(slt" + w + "(" + r + ","
								    + zero + ")," + one + "," + zero
								    + ")),select" + w + "(slt" + w
								    + "(" + one + "," + zero + "),"
								    + r + "," + zero + "))";
							}
						}
						const auto suffix = std::string( mode ) + "." + type
						    + " " + std::string( destination ) + ", " + reg
						    + ", 1";
						expect_shape( "mul." + suffix + ";",
						    { std::string( destination_value ) + " = "
						        + product } );
						expect_shape( "mad." + suffix + ", 2;",
						    { std::string( destination_value ) + " = add"
						        + result_width + "(" + product + ",c"
						        + result_width + "(2))" } );
					}
					for ( const auto& names :
					    { std::pair{ "min", "lt" }, { "max", "gt" } } )
					{
						expect_shape( std::string( names.first ) + "."
						        + type + " " + reg + ", " + reg + ", 1;",
						    { r + " = select" + w + "("
						        + std::string( sign ) + names.second + w
						        + "(" + r + "," + one + ")," + r + "," + one
						        + ")" } );
					}
				}
				expect_shape( "neg.s" + w + " " + reg + ", " + reg + "; abs.s" + w
				        + " " + reg + ", " + reg + ";",
				    { r + " = sub" + w + "(" + zero + "," + r + ")",
				        r + " = select" + w + "(slt" + w + "(" + r + "," + zero
				            + "),sub" + w + "(" + zero + "," + r + ")," + r
				            + ")" } );
			}
		}

		TEST( Lift, LowersLogicAndMovesIncludingPredicates )
		{
			for ( const auto& width :
			    { width_case{ 1, "%p", "r0" }, widths[ 1 ], widths[ 2 ], widths[ 3 ] } )
			{
				const auto w = std::to_string( width.bits );
				const auto type = width.bits == 1 ? "pred" : "b" + w;
				const auto r = std::string( width.value );
				const auto reg = std::string( width.reg );
				for ( const std::string_view op : { "and", "or", "xor" } )
				{
					expect_shape( std::string( op ) + "." + type + " " + reg
					        + ", " + reg + ", 1;",
					    { r + " = " + std::string( op ) + w + "(" + r + ",c" + w
					        + "(1))" } );
				}
				expect_shape( "not." + type + " " + reg + ", " + reg + "; mov."
				        + type + " " + reg + ", " + reg + ";",
				    { r + " = not" + w + "(" + r + ")", r + " = " + r } );
			}
			expect_shape( "mov.u16 %h, %k; mov.s32 %r, %si; mov.u32 %r, %u; mov.s64 "
			              "%rd, %sd; selp.b32 %r, %s, 7, %p;",
			    { "r5 = r6", "r1 = r11", "r1 = r10", "r3 = r4",
			        "r1 = select32(r0,r2,c32(7))" } );
		}

		TEST( Lift, PreservesClampedShiftsAndMasksAmountExpressions )
		{
			for ( const auto& width : widths )
			{
				if ( width.bits == 8 )
				{
					continue;
				}
				const auto w = std::to_string( width.bits );
				for ( const auto& names :
				    { std::pair{ "shl.b", "shl" }, { "shr.b", "shr" },
				        { "shr.u", "shr" }, { "shr.s", "sar" } } )
				{
					for ( const auto amount : { 0ull, 1ull,
					          static_cast<unsigned long long>( width.bits - 1 ),
					          static_cast<unsigned long long>( width.bits ),
					          static_cast<unsigned long long>( width.bits + 1 ),
					          64ull, 4294967295ull, 4294967296ull,
					          4294967359ull } )
					{
						expect_shape( std::string( names.first ) + w + " "
						        + std::string( width.reg ) + ", "
						        + std::string( width.reg ) + ", "
						        + std::to_string( amount ) + "U;",
						    { std::string( width.value ) + " = "
						        + names.second + w + "("
						        + std::string( width.value ) + ",c32("
						        + std::to_string( amount & 0xffffffff )
						        + "))" } );
					}
					for ( const auto& amount : { std::pair{ "%s", "r2" },
					          { "%u", "r10" }, { "%si", "r11" } } )
					{
						expect_shape( std::string( names.first ) + w + " "
						        + std::string( width.reg ) + ", "
						        + std::string( width.reg ) + ", "
						        + amount.first + ";",
						    { std::string( width.value ) + " = "
						        + names.second + w + "("
						        + std::string( width.value ) + ","
						        + amount.second + ")" } );
					}
				}
			}
		}

		TEST( Lift, MasksImmediateDataAtEveryOperandWidth )
		{
			for ( const auto& width : { width_case{ 1, "%p", "r0" }, widths[ 0 ],
			          widths[ 1 ], widths[ 2 ], widths[ 3 ] } )
			{
				for ( const auto& literal :
				    { std::pair{ "-1", 18446744073709551615ull },
				        { "0x100000001", 4294967297ull },
				        { "-18446744073709551615U", 1ull },
				        { "-9223372036854775808", 9223372036854775808ull } } )
				{
					const auto value = width.bits == 1
					    ? std::uint64_t{ literal.second != 0 }
					    : width.bits == 64
					    ? literal.second
					    : literal.second & ( ( 1ull << width.bits ) - 1 );
					const auto opcode = width.bits == 1 ? "mov.pred"
					    : width.bits == 8
					    ? "cvt.u8.u8"
					    : "mov.b" + std::to_string( width.bits );
					expect_shape( opcode + " " + std::string( width.reg ) + ", "
					        + literal.first + ";",
					    { std::string( width.value ) + " = c"
					        + std::to_string( width.bits ) + "("
					        + std::to_string( value ) + ")" } );
				}
			}
			expect_shape(
			    "mad.wide.u16 %r, 65537, -1, 0x100000001; st.global.u8 [%rd], 257;",
			    { "r1 = add32(mul32(zext32(c16(1)),zext32(c16(65535))),c32(1))",
			        "store(r3,c8(1))" } );
		}

		TEST( Lift, AcceptsBitSizeCompatibleFloatRegistersAndExactFloatLiteralBits )
		{
			expect_shape( "mov.b32 %r, %f;", { "r1 = r8" } );
			expect_shape( "mov.b32 %f, 0f3F800000;", { "r8 = c32(1065353216)" } );
			expect_shape( "mov.b64 %rd, 0d3FF0000000000000;",
			    { "r3 = c64(4607182418800017408)" } );
			expect_shape( "mov.b64 %rd, -1.5;", { "r3 = c64(13832806255468478464)" } );
			expect_shape( "mov.b64 %rd, 1e2;", { "r3 = c64(4636737291354636288)" } );
			expect_shape(
			    "st.global.b32 [%rd], 0fBF800000;", { "store(r3,c32(3212836864))" } );
			for ( const auto* body : { "ld.global.b32 %f, [%rd];",
			          "ld.global.b16 %f, [%rd];", "st.global.b16 [%rd], %f;" } )
			{
				const auto lifted = lift_text( module_text( body ) );
				EXPECT_TRUE( lifted ) << body << ": " << lifted.error().message;
			}
		}

		TEST( Lift, RejectsFloatLiteralsOutsideCompatibleOperandTypes )
		{
			struct literal_case
			{
				std::string_view body;
				std::string_view offending;
				std::string_view message;
			};
			constexpr std::string_view integer_context
			    = "floating-point literals require a floating-point or bit-size "
			      "instruction "
			      "type";
			constexpr literal_case cases[]{
			    { "add.u32 %r, %s, 0f3F800000;", "0f3F800000", integer_context },
			    { "add.s64 %rd, %sd, -1.5;", "-1.5", integer_context },
			    { "setp.eq.u32 %p, %r, 1.5;", "1.5", integer_context },
			    { "mov.pred %p, 1.0;", "1.0", integer_context },
			    { "st.global.u32 [%rd], 0f3F800000;", "0f3F800000", integer_context },
			    { "mov.b32 %r, 1.5;", "1.5",
			        "floating-point literal does not match the 32-bit operand size" },
			    { "@%p mov.b32 %r, 0d3FF0000000000000;", "0d3FF0000000000000",
			        "floating-point literal does not match the 32-bit operand size" },
			    { "mov.b64 %rd, 0f3F800000;", "0f3F800000",
			        "floating-point literal does not match the 64-bit operand size" },
			    { "mov.b16 %h, 0f3F800000;", "0f3F800000",
			        "floating-point literal does not match the 16-bit operand size" },
			};
			for ( const auto& item : cases )
			{
				SCOPED_TRACE( item.body );
				expect_body_error( item.body, item.offending, item.message );
			}
		}

		class LiftContext : public ::testing::Test
		{
		protected:
			void SetUp() override
			{
				auto parsed = parse_module( module_text( "ret;" ) );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				parsed_ = std::move( *parsed );
				for ( const auto& declaration : parsed_.entries.front().registers )
				{
					kernel_.variables.push_back(
					    width_of( declaration.type.bits ) );
				}
				context_.emplace( parsed_, parsed_.entries.front(), kernel_ );
			}

			std::expected<std::uint64_t, diagnostic> literal(
			    std::uint64_t value, literal_kind kind, scalar_type type )
			{
				const auto id = context_->read_operand(
				    operand{ immediate{ value, kind }, source_span{ 3, 4 } },
				    type );
				if ( !id )
				{
					return std::unexpected( id.error() );
				}
				const auto& expression = kernel_.expressions.at( id->index );
				EXPECT_EQ( expression.type, width_of( type.bits ) );
				return std::get<ir::constant>( expression.operation ).value;
			}

			void expect_literal( std::uint64_t value, literal_kind kind,
			    scalar_type type, std::uint64_t expected )
			{
				SCOPED_TRACE( value );
				const auto read = literal( value, kind, type );
				ASSERT_TRUE( read ) << read.error().message;
				EXPECT_EQ( *read, expected );
			}

			void expect_literal_error( std::uint64_t value, literal_kind kind,
			    scalar_type type, std::string_view message )
			{
				const auto read = literal( value, kind, type );
				ASSERT_FALSE( read );
				EXPECT_EQ( read.error().message, message );
				EXPECT_EQ( read.error().span.offset, 3u );
				EXPECT_EQ( read.error().span.length, 4u );
			}

			static constexpr scalar_type f16{ type_class::floating_point, 16 };
			static constexpr scalar_type f32{ type_class::floating_point, 32 };
			static constexpr scalar_type f64{ type_class::floating_point, 64 };
			static constexpr auto single = literal_kind::single_precision_bits;
			static constexpr auto real = literal_kind::double_precision;
			static constexpr auto integer = literal_kind::integer;

			ptx::module parsed_;
			ir::kernel kernel_;
			std::optional<lift_context> context_;
		};

		TEST_F( LiftContext, UsesSingleBitsExactlyAndRoundsDoublesToNearestEvenSingle )
		{
			for ( const std::uint64_t bits : { 0x3f800000ull, 0x7f800001ull,
			          0x80000001ull, 0xffc00000ull, 0x00000000ull } )
			{
				expect_literal( bits, single, f32, bits );
			}
			constexpr std::pair<std::uint64_t, std::uint64_t> rounded[]{
			    { 0x3ff0000000000000, 0x3f800000 }, { 0x3fb999999999999a, 0x3dcccccd },
			    { 0x3ff0000010000000, 0x3f800000 }, { 0x3ff0000030000000, 0x3f800002 },
			    { 0x48078287f49c4a1d, 0x7f800000 }, { 0xc8078287f49c4a1d, 0xff800000 },
			    { 0x47effffff0000000, 0x7f800000 }, { 0x47efffffefffffe0, 0x7f7fffff },
			    { 0x36a0000000000000, 0x00000001 }, { 0x3690000000000000, 0x00000000 },
			    { 0x3698000000000000, 0x00000001 }, { 0x380fffffe0000000, 0x00800000 },
			    { 0x0000000000000001, 0x00000000 }, { 0x8000000000000000, 0x80000000 },
			    { 0x7ff0000000000000, 0x7f800000 }, { 0xfff0000000000000, 0xff800000 },
			    { 0x7ff8000000000000, 0x7fc00000 }, { 0x7ff0000000000001, 0x7fc00000 },
			    { 0x7ff4000000000000, 0x7fe00000 } };
			for ( const auto& [ bits, expected ] : rounded )
			{
				expect_literal( bits, real, f32, expected );
			}
		}

		TEST_F( LiftContext, KeepsDoubleBitsAndRejectsSingleBitsInDoubleContexts )
		{
			for ( const std::uint64_t bits : { 0x7ff0000000000001ull,
			          0xbff8000000000000ull, 0x0000000000000001ull } )
			{
				expect_literal( bits, real, f64, bits );
			}
			for ( const std::uint64_t bits :
			    { 0x3f800000ull, 0x00000000ull, 0x7fc00000ull } )
			{
				expect_literal_error( bits, single, f64,
				    "single-precision hexadecimal literal is ambiguous in a .f64 "
				    "context" );
			}
		}

		TEST_F( LiftContext, AppliesLiteralKindRulesForEveryOperandClass )
		{
			expect_literal_error( 1, integer, f32,
			    "integer literals cannot be used as floating-point operands" );
			expect_literal_error( 0, integer, f64,
			    "integer literals cannot be used as floating-point operands" );
			expect_literal_error(
			    0x3c00, single, f16, "literal operands of type .f16 are unsupported" );
			expect_literal_error( 0x3ff0000000000000, real,
			    { type_class::unsigned_integer, 64 },
			    "floating-point literals require a floating-point or bit-size "
			    "instruction "
			    "type" );
			expect_literal_error( 0x3f800000, single, { type_class::predicate, 1 },
			    "floating-point literals require a floating-point or bit-size "
			    "instruction "
			    "type" );
			expect_literal_error( 0x3ff0000000000000, real, { type_class::bit, 32 },
			    "floating-point literal does not match the 32-bit operand size" );
			expect_literal( 0x3f800000, single, { type_class::bit, 32 }, 0x3f800000 );
			expect_literal(
			    0x7ff0000000000001, real, { type_class::bit, 64 }, 0x7ff0000000000001 );
			expect_literal(
			    0x12345, integer, { type_class::signed_integer, 16 }, 0x2345 );
			expect_literal( 2, integer, { type_class::predicate, 1 }, 1 );
			expect_literal(
			    0x8000000000000000, integer, { type_class::predicate, 1 }, 1 );
			expect_literal( 0, integer, { type_class::predicate, 1 }, 0 );
		}

		TEST_F( LiftContext, ReadsTypedRegistersAtTheInstructionWidth )
		{
			const auto single_register = context_->read_operand(
			    operand{ register_id{ 8 }, source_span{ 0, 2 } }, f32 );
			ASSERT_TRUE( single_register );
			EXPECT_TRUE( std::holds_alternative<ir::variable_read>(
			    kernel_.expressions.at( single_register->index ).operation ) );
			const auto chopped = context_->read_operand(
			    operand{ register_id{ 3 }, source_span{ 0, 3 } },
			    { type_class::bit, 32 } );
			ASSERT_TRUE( chopped );
			const auto& expression = kernel_.expressions.at( chopped->index );
			EXPECT_EQ( expression.type, ir::width::b32 );
			EXPECT_TRUE( std::holds_alternative<ir::truncate>( expression.operation ) );
		}

		TEST_F( LiftContext, ChecksRegistersAgainstTable26And27Rules )
		{
			struct register_case
			{
				std::uint32_t index;
				operand_role role;
				scalar_type expected;
				std::string_view message;
			};
			using enum operand_role;
			constexpr scalar_type b16{ type_class::bit, 16 };
			constexpr scalar_type b32{ type_class::bit, 32 };
			constexpr scalar_type b64{ type_class::bit, 64 };
			constexpr scalar_type u32{ type_class::unsigned_integer, 32 };
			constexpr register_case cases[]{ { 8, exact, f32, "" },
			    { 1, exact, f32, "" }, { 8, exact, b32, "" },
			    { 3, relaxed_destination, f32, "" }, { 8, relaxed_source, b16, "" },
			    { 10, exact, u32, "" },
			    { 8, exact, f64,
			        "expected a 64-bit floating-point or bit-size register" },
			    { 10, exact, f32,
			        "expected a 32-bit floating-point or bit-size register" },
			    { 8, relaxed_destination, f16,
			        "expected a 16-bit floating-point register or a bit-size register "
			        "of at least 16 bits" },
			    { 8, exact, u32, "expected a 32-bit integer or bit-size register" },
			    { 8, relaxed_source, u32,
			        "expected an integer or bit-size register of at least 32 bits" },
			    { 0, exact, b32, "expected a 32-bit register" },
			    { 3, exact, b32, "expected a 32-bit register" },
			    { 1, relaxed_source, b64, "expected a register of at least 64 bits" },
			    { 8, predicate, { type_class::predicate, 1 },
			        "expected a .pred register" },
			    { 8, address, { type_class::unsigned_integer, 64 },
			        "expected a 64-bit address register" } };
			for ( const auto& item : cases )
			{
				SCOPED_TRACE( std::string( item.message ) + " #"
				    + std::to_string( item.index ) );
				const auto checked = context_->check_register(
				    { register_id{ item.index }, source_span{ 5, 2 } }, item.role,
				    item.expected );
				if ( item.message.empty() )
				{
					EXPECT_TRUE( checked ) << checked.error().message;
					continue;
				}
				ASSERT_FALSE( checked );
				EXPECT_EQ( checked.error().message, item.message );
				EXPECT_EQ( checked.error().span.offset, 5u );
			}
		}

		TEST_F( LiftContext, AllocatesOneHiddenCarryFlagPerKernel )
		{
			const auto before = kernel_.variables.size();
			const auto carry = context_->hidden_variable( hidden_kind::carry_flag );
			EXPECT_EQ( carry.index, before );
			EXPECT_EQ( context_->hidden_variable( hidden_kind::carry_flag ), carry );
			ASSERT_EQ( kernel_.variables.size(), before + 1 );
			EXPECT_EQ( kernel_.variables.back(), ir::width::b1 );
			ir::kernel other;
			other.variables = { ir::width::b32 };
			lift_context separate( parsed_, parsed_.entries.front(), other );
			EXPECT_EQ( separate.hidden_variable( hidden_kind::carry_flag ).index, 1u );
			EXPECT_EQ( other.variables.size(), 2u );
		}

		TEST( Lift, MapsEveryComparisonRelationAndSelectionType )
		{
			const std::array relations{
			    "eq", "ne", "lt", "le", "gt", "ge", "lo", "ls", "hi", "hs" };
			const std::array unsigned_relations{ "ult", "ule", "ugt", "uge" };
			for ( const auto& width : widths )
			{
				if ( width.bits == 8 )
				{
					continue;
				}
				const auto w = std::to_string( width.bits );
				for ( const std::string_view kind : { "b", "u", "s" } )
				{
					const auto type = std::string( kind ) + w;
					for ( std::size_t index = 0; index < relations.size();
					    ++index )
					{
						if ( ( kind == "b" && index >= 2 )
						    || ( kind != "u" && index >= 6 ) )
						{
							continue;
						}
						const auto relation = index >= 6
						    ? std::string( unsigned_relations[ index - 6 ] )
						    : std::string( index < 2 ? ""
						              : kind == "s"  ? "s"
						                             : "u" )
						        + relations[ index ];
						expect_shape( "setp."
						        + std::string( relations[ index ] ) + "."
						        + type + " %p, " + std::string( width.reg )
						        + ", 1;",
						    { "r0 = " + relation + w + "("
						        + std::string( width.value ) + ",c" + w
						        + "(1))" } );
					}
					expect_shape( "selp." + type + " "
					        + std::string( width.reg ) + ", 1, "
					        + std::string( width.reg ) + ", %q;",
					    { std::string( width.value ) + " = select" + w + "(r9,c"
					        + w + "(1)," + std::string( width.value ) + ")" } );
				}
			}
		}

		TEST( Lift, MapsAllSpecialRegistersComponentsAndInstructionTypes )
		{
			const std::array inputs{ "tid", "ntid", "ctaid", "nctaid" };
			const std::array outputs{ "thread", "block_size", "block", "grid" };
			for ( const std::string_view type : { "u32", "b32", "s32" } )
			{
				for ( std::size_t kind = 0; kind < inputs.size(); ++kind )
				{
					for ( const std::string_view component : { "x", "y", "z" } )
					{
						expect_shape( "mov." + std::string( type )
						        + " %r, %" + inputs[ kind ] + "."
						        + std::string( component ) + ";",
						    { "r1 = " + std::string( outputs[ kind ] ) + "."
						        + std::string( component ) } );
					}
					expect_shape( "mov." + std::string( type ) + " %r, %"
					        + inputs[ kind ] + ".w;",
					    { "r1 = c32(0)" } );
				}
			}
		}

		TEST( Lift, ExtendsLoadsAndChopsStoresForEveryWidthPairAndSignedness )
		{
			for ( const auto& instruction : widths )
			{
				for ( const auto& storage : widths )
				{
					if ( storage.bits < instruction.bits )
					{
						continue;
					}
					for ( const std::string_view kind : { "b", "u", "s" } )
					{
						const auto w = std::to_string( instruction.bits );
						const auto type = std::string( kind ) + w;
						const auto loaded = resize_description(
						    "load" + w + "(r4)", instruction.bits,
						    storage.bits, kind == "s" );
						for ( const std::string_view opcode :
						    { "ld.global.", "ld.global.nc." } )
						{
							expect_shape( std::string( opcode ) + type
							        + " " + std::string( storage.reg )
							        + ", [%sd];",
							    { std::string( storage.value ) + " = "
							        + loaded } );
						}
						expect_shape( "st.global." + type + " [%sd], "
						        + std::string( storage.reg ) + ";",
						    { "store(r4,"
						        + resize_description(
						            std::string( storage.value ),
						            storage.bits, instruction.bits, false )
						        + ")" } );
					}
				}
			}
			expect_shape( "ld.global.s8 %rd, [%sd+-8]; st.global.b16 [%rd+6], %s; "
			              "ld.global.nc.u32 %r, [%rd-4];",
			    { "r3 = sext64(load8(add64(r4,c64(18446744073709551608))))",
			        "store(add64(r3,c64(6)),trunc16(r2))",
			        "r1 = load32(add64(r3,c64(18446744073709551612)))" } );
		}

		TEST( Lift, ImplementsConversionTable15AndBothRelaxedOperandsForEveryWidthPair )
		{
			for ( const auto& source : widths )
			{
				for ( const auto& destination : widths )
				{
					for ( const auto& source_register : widths )
					{
						if ( source_register.bits < source.bits )
						{
							continue;
						}
						for ( const auto& destination_register : widths )
						{
							if ( destination_register.bits
							    < destination.bits )
							{
								continue;
							}
							for ( const std::string_view source_kind :
							    { "u", "s" } )
							{
								for ( const std::string_view
								          destination_kind :
								    { "u", "s" } )
								{
									auto value
									    = resize_description(
									        std::string(
									            source_register
									                .value ),
									        source_register
									            .bits,
									        source.bits,
									        false );
									value = resize_description(
									    value, source.bits,
									    destination.bits,
									    source_kind == "s" );
									value = resize_description(
									    value, destination.bits,
									    destination_register
									        .bits,
									    destination_kind
									        == "s" );
									expect_shape( "cvt."
									        + std::string(
									            destination_kind )
									        + std::to_string(
									            destination
									                .bits )
									        + "."
									        + std::string(
									            source_kind )
									        + std::to_string(
									            source.bits )
									        + " "
									        + std::string(
									            destination_register
									                .reg )
									        + ", "
									        + std::string(
									            source_register
									                .reg )
									        + ";",
									    { std::string(
									          destination_register
									              .value )
									        + " = " + value } );
								}
							}
						}
					}
				}
			}
		}

		TEST( Lift, ReadsParameterOffsetsLittleEndianAndExtendsByLoadType )
		{
			struct parameter_case
			{
				unsigned bits;
				std::string_view name;
				std::string_view value;
			};
			for ( const auto& parameter :
			    { parameter_case{ 8, "n8", "param2" }, { 16, "n16", "param3" },
			        { 32, "n", "param0" }, { 64, "ptr", "param1" } } )
			{
				for ( const auto& instruction : widths )
				{
					if ( instruction.bits > parameter.bits )
					{
						continue;
					}
					for ( unsigned offset = 0;
					    offset <= ( parameter.bits - instruction.bits ) / 8;
					    ++offset )
					{
						for ( const auto& destination : widths )
						{
							if ( destination.bits < instruction.bits )
							{
								continue;
							}
							for ( const std::string_view kind :
							    { "b", "u", "s" } )
							{
								auto value = std::string(
								    parameter.value );
								if ( offset != 0 )
								{
									value = "shr"
									    + std::to_string(
									        parameter.bits )
									    + "(" + value + ",c32("
									    + std::to_string(
									        offset * 8 )
									    + "))";
								}
								value = resize_description( value,
								    parameter.bits,
								    instruction.bits, false );
								value = resize_description( value,
								    instruction.bits,
								    destination.bits, kind == "s" );
								expect_shape( "ld.param."
								        + std::string( kind )
								        + std::to_string(
								            instruction.bits )
								        + " "
								        + std::string(
								            destination.reg )
								        + ", ["
								        + std::string(
								            parameter.name )
								        + "+"
								        + std::to_string( offset )
								        + "];",
								    { std::string(
								          destination.value )
								        + " = " + value } );
							}
						}
					}
				}
			}
			for ( const auto& body :
			    { "ld.param.u64 %rd, [n];", "ld.param.u32 %r, [n+1];",
			        "ld.param.u8 %r, [n-1];", "ld.param.u8 %r, [n+4];",
			        "ld.param.u64 %rd, [ptr+1];", "ld.param.u16 %r, [ptr+7];",
			        "ld.param.u8 %r, [ptr+2147483647];" } )
			{
				const auto parameter
				    = std::string_view( body ).contains( "[ptr" ) ? "ptr" : "n";
				expect_body_error( body, parameter,
				    "parameter load is outside the declared parameter" );
			}
		}

		TEST( Lift, LowersAggregateParametersGridConstantsAndParameterWindow )
		{
			const auto entry = []( std::string_view parameters, std::string_view body,
			                       std::string_view version = "9.5",
			                       std::string_view target = "sm_80" )
			{
				return ".version " + std::string( version ) + "\n.target "
				    + std::string( target )
				    + "\n.address_size 64\n.visible .entry kernel("
				    + std::string( parameters ) + ")\n{\n"
				    + ".reg .b32 %r<4>; .reg .b64 %rd<4>; .reg .pred %p;\n"
				    + std::string( body ) + "\n}\n";
			};
			const auto text = entry(
			    ".param .align 8 .b8 s[24], .param .f32 f, .param .align 8 .b8 w[8], "
			    ".param .align 4 .s32 t[8]",
			    "ld.param.u32 %r1, [s+4];\n"
			    "ld.param.u8 %r1, [w+3];\nld.param.s32 %r1, [t+28];\n"
			    "mov.b64 %rd1, t;\nld.param.u32 %r2, [%rd1+4];\n"
			    "cvta.param.u64 %rd2, %rd1;\ncvta.to.param.u64 %rd3, %rd2;" );
			const auto lifted = lift_text( text );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			EXPECT_EQ( kernel.parameters,
			    ( std::vector<ir::parameter>{ { ir::width::b8, 24, 8 },
			        { ir::width::b32, 4, 4, false, true }, { ir::width::b64, 8, 8 },
			        { ir::width::b8, 32, 4, true } } ) );
			const auto statements = describe( kernel );
			EXPECT_EQ( statements[ 0 ], "r1 = param32(0+4)" );
			EXPECT_EQ( statements[ 1 ], "r1 = zext32(trunc8(shr64(param2,c32(24))))" );
			EXPECT_EQ( statements[ 2 ], "r1 = param32(3+28)" );
			EXPECT_EQ( statements[ 3 ], "r5 = address(param3)" );
			EXPECT_EQ( statements[ 4 ], "r2 = param_load32(add64(r5,c64(4)))" );

			const auto error
			    = [ & ]( const std::string& source, std::string_view offending,
			          std::string_view message )
			{ expect_error( source, source.rfind( offending ), offending, message ); };
			error( entry( ".param .align 8 .b8 odd[20]", "ret;" ), "odd",
			    "kernel parameter size must be a multiple of its alignment" );
			error( entry( ".param .align 4 .b8 big[4400]", "ret;", "8.0" ), "kernel",
			    "kernel parameters exceed 4352 bytes" );
			error( entry( ".param .align 4 .b8 big[32768]", "ret;" ), "kernel",
			    "kernel parameters exceed 32764 bytes" );
			const auto copies = lift_text( entry( ".param .u32 n",
			    "cvta.param.u64 %rd1, n;\ncvta.to.param.u64 %rd2, %rd1;\n"
			    "cvta.param.u64 %rd3, %rd2;",
			    "7.8", "sm_60" ) );
			ASSERT_TRUE( copies ) << copies.error().message;
			const auto& copy = copies->kernels.front();
			EXPECT_FALSE( copy.parameters.front().grid_constant );
			EXPECT_EQ( describe( copy ),
			    ( std::vector<std::string>{
			        "r5 = address(param0)", "r6 = r5", "r7 = r6" } ) );
			error( entry( ".param .u32 n", "add.u32 %r1, n, 1;" ), "n",
			    "parameter operands are only supported by mov and cvta" );
			error( entry( ".param .u32 n", "cvta.param.u64 %rd1, %rd2;", "7.6" ),
			    "cvta.param.u64", "'cvta.param.u64' requires PTX 7.7 or newer" );
			error( entry( ".param .u32 n", "ld.param.u32 %r1, [%r2];" ), "%r2",
			    "expected a 64-bit address register" );
			error( entry( ".param .u32 n", "cvta.global.u64 %rd1, n;" ), "n",
			    "expected an address register or variable" );
			const auto linked
			    = []( std::string_view version, std::string_view declaration )
			{
				return ".version " + std::string( version )
				    + "\n.target sm_20\n.address_size 64\n"
				    + std::string( declaration )
				    + "\n.visible .entry kernel() { ret; }\n";
			};
			error( linked( "3.0", ".weak .global .b32 w;" ), ".weak",
			    "'.weak' requires PTX 3.1 or newer" );
			error( linked( "4.3", ".common .global .b32 w;" ), ".common",
			    "'.common' requires PTX 5.0 or newer" );
			ASSERT_TRUE( lift_text( linked( "5.0", ".common .global .b32 w;" ) ) );
		}

		TEST( Lift, PreservesExplicitFloatKernelScalarsWithoutChangingTheirBits )
		{
			const auto entry = []( std::string_view parameters, std::string_view body )
			{
				return ".version 9.5\n.target sm_80\n.address_size 64\n"
				       ".visible .entry kernel("
				    + std::string( parameters ) + ")\n{\n.reg .b64 %rd<2>;\n"
				    + std::string( body ) + "\n}\n";
			};
			const auto lifted = lift_text(
			    entry( ".param .f32 f, .param .f64 d, .param .u32 u, .param .b32 b, "
			           ".param .f16 h, .param .f32 a[4], .param .f32 one[1]",
			        "ret;" ) );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& parameters = lifted->kernels.front().parameters;
			ASSERT_EQ( parameters.size(), 7u );
			EXPECT_EQ( parameters[ 0 ],
			    ( ir::parameter{ ir::width::b32, 4, 4, false, true } ) );
			EXPECT_EQ( parameters[ 1 ],
			    ( ir::parameter{ ir::width::b64, 8, 8, false, true } ) );
			EXPECT_EQ( parameters[ 2 ], ( ir::parameter{ ir::width::b32, 4, 4 } ) );
			EXPECT_EQ( parameters[ 3 ], ( ir::parameter{ ir::width::b32, 4, 4 } ) );
			EXPECT_EQ( parameters[ 4 ], ( ir::parameter{ ir::width::b16, 2, 2 } ) );
			EXPECT_EQ( parameters[ 5 ], ( ir::parameter{ ir::width::b8, 16, 4 } ) );
			EXPECT_EQ( parameters[ 6 ], ( ir::parameter{ ir::width::b32, 4, 4 } ) );

			const auto grid
			    = lift_text( entry( ".param .f32 f", "cvta.param.u64 %rd1, f;" ) );
			ASSERT_TRUE( grid ) << grid.error().message;
			EXPECT_EQ( grid->kernels.front().parameters.front(),
			    ( ir::parameter{ ir::width::b32, 4, 4, true, true } ) );

			const auto functions
			    = lift_text( ".version 9.5\n.target sm_80\n.address_size 64\n"
			                 ".visible .func f(.param .f32 x)\n{\nret;\n}\n"
			                 ".visible .entry kernel(.param .u32 n)\n{\nret;\n}\n" );
			ASSERT_TRUE( functions ) << functions.error().message;
			ASSERT_EQ( functions->functions.size(), 1u );
			ASSERT_EQ( functions->functions.front().parameters.size(), 1u );
			// Device calls use the bit ABI even for floating-point parameters.
			EXPECT_EQ( functions->functions.front().parameters.front(),
			    ( ir::parameter{ ir::width::b32, 4, 4 } ) );
		}

		TEST( Lift, CarriesKernelPointerSpaceAndAlignment )
		{
			const auto entry = []( std::string_view parameters )
			{
				return ".version 9.5\n.target sm_80\n.address_size 64\n"
				       ".visible .entry kernel("
				    + std::string( parameters ) + ")\n{\nret;\n}\n";
			};
			const auto lifted = lift_text(
			    entry( ".param .u64 .ptr .global .align 16 p, "
			           ".param .u32 .ptr.shared.align 8 q, .param .u64 .ptr r, "
			           ".param .u64 plain" ) );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& parameters = lifted->kernels.front().parameters;
			ASSERT_EQ( parameters.size(), 4u );
			EXPECT_EQ( parameters[ 0 ],
			    ( ir::parameter{ ir::width::b64, 8, 8, false, false,
			        ir::address_space::global, 16 } ) );
			EXPECT_EQ( parameters[ 1 ],
			    ( ir::parameter{ ir::width::b32, 4, 4, false, false,
			        ir::address_space::shared, 8 } ) );
			EXPECT_EQ( parameters[ 2 ],
			    ( ir::parameter{ ir::width::b64, 8, 8, false, false,
			        ir::address_space::generic, 0 } ) );
			EXPECT_EQ( parameters[ 3 ], ( ir::parameter{ ir::width::b64, 8, 8 } ) );
		}

		TEST( Lift, PreservesGuardsOnEveryInstructionFamily )
		{
			const std::array bodies{
			    "ld.param.u32 %r, [n];",
			    "ld.global.u32 %r, [%rd];",
			    "ld.global.nc.u32 %r, [%rd];",
			    "st.global.u32 [%rd], %r;",
			    "mov.u32 %r, %s;",
			    "mov.u32 %r, %nctaid.z;",
			    "add.u32 %r, %s, 1;",
			    "neg.s32 %r, %s;",
			    "mad.wide.u32 %rd, %r, %s, 1;",
			    "setp.eq.u32 %p, %r, 1;",
			    "selp.u32 %r, %s, 0, %p;",
			    "cvt.u64.s32 %rd, %r;",
			    "cvta.to.global.u64 %rd, %sd;",
			    "cvta.global.u64 %rd, %sd;",
			    "ret;",
			};
			for ( const auto* body : bodies )
			{
				const auto plain = lift_text( module_text( body ) );
				ASSERT_TRUE( plain ) << plain.error().message;
				const auto expected = describe( plain->kernels.front() ).front();
				expect_shape(
				    "@%p " + std::string( body ), { "if r0: " + expected } );
				expect_shape(
				    "@!%p " + std::string( body ), { "unless r0: " + expected } );
			}
			expect_shape( "cvta.to.global.u64 %rd, %sd; cvta.global.u64 %rd, %sd;",
			    { "r3 = to_global64(r4)", "r3 = to_generic64(r4)" } );
			expect_shape( "start: alias: @%p bra done; @!%p bra start; bra alias; "
			              "done: ret; end:",
			    { "L0", "L1", "if r0: branch L2", "unless r0: branch L0", "branch L1",
			        "L2", "return", "L3" } );
		}

		TEST( Lift, KeepsPointerParametersInTheBitValueWindow )
		{
			const auto entry = []( std::string_view parameters, std::string_view body )
			{
				return ".version 9.5\n.target sm_80\n.address_size 64\n"
				       ".visible .entry kernel("
				    + std::string( parameters )
				    + ")\n{\n"
				      ".reg .b64 %rd<4>; .reg .u32 %r<2>;\n"
				    + std::string( body ) + "\n}\n";
			};
			const auto lifted = lift_text(
			    entry( ".param .u64 .ptr .local localp, .param .u64 .ptr .const table, "
			           ".param .u64 .ptr moved, .param .u32 .ptr .global narrow",
			        "ld.param.u64 %rd1, [localp];\nld.param.u64 %rd2, [table];\n"
			        "ld.param.u32 %r1, [narrow];\nmov.b64 %rd3, moved;" ) );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.front();
			const auto& parameters = kernel.parameters;
			ASSERT_EQ( parameters.size(), 4u );
			// The window space describes the address, not the width of its storage.
			EXPECT_EQ( parameters[ 0 ],
			    ( ir::parameter{ ir::width::b64, 8, 8, false, false,
			        ir::address_space::local, 0 } ) );
			EXPECT_EQ( parameters[ 1 ],
			    ( ir::parameter{ ir::width::b64, 8, 8, false, false,
			        ir::address_space::constant, 0 } ) );
			EXPECT_EQ( parameters[ 2 ],
			    ( ir::parameter{ ir::width::b64, 8, 8, true, false,
			        ir::address_space::generic, 0 } ) );
			EXPECT_EQ( parameters[ 3 ],
			    ( ir::parameter{ ir::width::b32, 4, 4, false, false,
			        ir::address_space::global, 0 } ) );
			std::size_t reads{};
			std::optional<std::uint32_t> addressed;
			for ( const auto& expression : kernel.expressions )
			{
				if ( const auto* read
				    = std::get_if<ir::parameter_read>( &expression.operation ) )
				{
					++reads;
					EXPECT_EQ( expression.type,
					    parameters[ read->parameter.index ].type );
				}
				else if ( const auto* address
				    = std::get_if<ir::parameter_address>( &expression.operation ) )
				{
					addressed = address->parameter.index;
				}
			}
			EXPECT_EQ( reads, 3u );
			ASSERT_TRUE( addressed );
			EXPECT_EQ( *addressed, 2u );
		}

		TEST( Lift, PreservesVectorAddFixtureAndWideMultiplyArenaOrder )
		{
			std::ifstream input(
			    std::filesystem::path( KERNELDEC_FIXTURE_DIR ) / "vector_add_u32.ptx",
			    std::ios::binary );
			ASSERT_TRUE( input );
			const std::string text( ( std::istreambuf_iterator<char>( input ) ),
			    std::istreambuf_iterator<char>() );
			const auto lifted = lift_text( text );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.at( 0 );
			EXPECT_EQ( kernel.name, "vector_add_u32" );
			EXPECT_EQ( kernel.parameters,
			    ( std::vector<ir::parameter>{ { ir::width::b64, 8, 8 },
			        { ir::width::b64, 8, 8 }, { ir::width::b64, 8, 8 },
			        { ir::width::b32, 4, 4 } } ) );
			const auto statements = describe( kernel );
			ASSERT_EQ( statements.size(), 25u );
			EXPECT_EQ( statements[ 0 ], "r11 = param0" );
			EXPECT_EQ( statements[ 3 ], "r14 = zext64(param3)" );
			EXPECT_EQ( statements[ 6 ], "r15 = mul64(zext64(r3),zext64(r4))" );
			EXPECT_EQ( statements[ 10 ], "r1 = uge64(r10,r14)" );
			EXPECT_EQ( statements[ 11 ], "if r1: branch L0" );
			EXPECT_EQ( statements[ 12 ], "r17 = to_global64(r11)" );
			EXPECT_EQ( statements[ 22 ], "store(r23,r8)" );
			EXPECT_EQ( statements[ 23 ], "L0" );
			EXPECT_EQ( statements[ 24 ], "return" );
			const auto multiply
			    = lift_text( module_text( "mul.wide.u32 %rd, %r, 2;" ) );
			ASSERT_TRUE( multiply ) << multiply.error().message;
			EXPECT_EQ( describe_expressions( multiply->kernels.front() ),
			    ( std::vector<std::string>{ "r1", "zext64(r1)", "c32(2)",
			        "zext64(c32(2))", "mul64(zext64(r1),zext64(c32(2)))" } ) );
		}

		void expect_hand_built_error(
		    const module& input, source_span span, std::string_view message )
		{
			const auto lifted = lift( input );
			ASSERT_FALSE( lifted );
			EXPECT_EQ( lifted.error().message, message );
			EXPECT_EQ( lifted.error().span.offset, span.offset );
			EXPECT_EQ( lifted.error().span.length, span.length );
		}

		TEST( Lift, BoundsChecksEveryRegisterOperandIncludingGuards )
		{
			const std::array bodies{
			    "ld.param.u32 %r, [n];",
			    "ld.global.u32 %r, [%rd];",
			    "st.global.u32 [%rd], %r;",
			    "mov.u32 %r, %s;",
			    "mov.u32 %r, %tid.x;",
			    "mul.wide.u32 %rd, %r, %s;",
			    "add.u32 %r, %s, %u;",
			    "neg.s32 %r, %s;",
			    "mad.wide.u32 %rd, %r, %s, %sd;",
			    "shl.b64 %rd, %sd, %r;",
			    "setp.eq.u32 %p, %r, %s;",
			    "selp.u32 %r, %s, %u, %p;",
			    "cvt.u64.u32 %rd, %r;",
			    "cvta.to.global.u64 %rd, %sd;",
			    "cvta.global.u64 %rd, %sd;",
			};
			const source_span bad_span{ 57, 9 };
			const auto invalid = std::numeric_limits<std::uint32_t>::max();
			for ( const auto* body : bodies )
			{
				SCOPED_TRACE( body );
				const auto parsed = parse_module( module_text( body ) );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto original
				    = parsed->entries.front().instructions.front().operation;
				unsigned count = 0;
				std::visit(
				    [ & ]( const auto& op )
				    {
					    if constexpr ( requires {
						                   {
							                   op.destination
						                   } -> std::same_as<
						                       const register_operand&>;
					                   } )
					    {
						    ++count;
					    }
					    if constexpr ( requires { op.address; } )
					    {
						    if ( std::holds_alternative<register_id>(
						             op.address.base ) )
						    {
							    ++count;
						    }
					    }
					    if constexpr ( requires { op.source.value; } )
					    {
						    ++count;
					    }
					    else if constexpr ( requires { op.source.id; } )
					    {
						    ++count;
					    }
					    if constexpr ( requires { op.left; } )
					    {
						    count += 2;
					    }
					    if constexpr ( requires { op.addend; } )
					    {
						    ++count;
					    }
					    if constexpr ( requires { op.condition; } )
					    {
						    count += 3;
					    }
				    },
				    original );
				for ( unsigned bad_index = 0; bad_index < count; ++bad_index )
				{
					auto input = *parsed;
					unsigned index = 0;
					const auto corrupt_register = [ & ]( register_operand& reg )
					{
						if ( index++ == bad_index )
						{
							reg = { { invalid }, bad_span };
						}
					};
					const auto corrupt_value = [ & ]( operand& value )
					{
						if ( index++ == bad_index )
						{
							value
							    = { register_id{ invalid }, bad_span };
						}
					};
					std::visit(
					    [ & ]( auto& op )
					    {
						    if constexpr ( requires {
							                   corrupt_register(
							                       op.destination );
						                   } )
						    {
							    corrupt_register( op.destination );
						    }
						    if constexpr ( requires { op.address; } )
						    {
							    if ( std::holds_alternative<
							             register_id>( op.address.base )
							        && index++ == bad_index )
							    {
								    op.address.base
								        = register_id{ invalid };
								    op.address.base_span = bad_span;
							    }
						    }
						    if constexpr ( requires { op.source.value; } )
						    {
							    corrupt_value( op.source );
						    }
						    else if constexpr ( requires { op.source.id; } )
						    {
							    corrupt_register( op.source );
						    }
						    if constexpr ( requires {
							                   corrupt_value( op.left );
						                   } )
						    {
							    corrupt_value( op.left );
							    corrupt_value( op.right );
						    }
						    if constexpr ( requires {
							                   corrupt_value(
							                       op.addend );
						                   } )
						    {
							    corrupt_value( op.addend );
						    }
						    if constexpr ( requires { op.condition; } )
						    {
							    corrupt_value( op.when_true );
							    corrupt_value( op.when_false );
							    corrupt_register( op.condition );
						    }
					    },
					    input.entries.front().instructions.front().operation );
					expect_hand_built_error(
					    input, bad_span, "register ID is out of range" );
				}
				auto guarded = *parsed;
				guarded.entries.front().instructions.front().guard
				    = predicate_guard{ { { invalid }, bad_span }, true };
				expect_hand_built_error(
				    guarded, bad_span, "register ID is out of range" );
			}
		}

		TEST( Lift, BoundsChecksParametersLabelsAndHandBuiltOffsets )
		{
			const source_span span{ 73, 6 };
			auto parsed
			    = parse_module( module_text( "ld.param.u32 %r, [n]; done: ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			auto input = *parsed;
			auto& address
			    = std::get<load>( input.entries.front().instructions.front().operation )
			          .address;
			address.base = parameter_id{ std::numeric_limits<std::uint32_t>::max() };
			address.base_span = span;
			expect_hand_built_error( input, span, "parameter ID is out of range" );
			address.base = parameter_id{ 0 };
			for ( const auto offset : { std::numeric_limits<std::int64_t>::min(),
			          std::numeric_limits<std::int64_t>::max() } )
			{
				address.offset = offset;
				expect_hand_built_error( input, span,
				    "parameter load is outside the declared parameter" );
			}
			input = *parsed;
			input.entries.front().instructions.front().operation
			    = branch{ false, { { 1 }, span } };
			expect_hand_built_error( input, span, "label ID is out of range" );
			input.entries.front().labels.front() = { "bad", span, 3 };
			expect_hand_built_error(
			    input, span, "label instruction index is out of range" );
			input.entries.front().instructions.clear();
			expect_hand_built_error(
			    input, span, "label instruction index is out of range" );
			auto global = parse_module( module_text( "ld.global.u32 %r, [%rd];" ) );
			ASSERT_TRUE( global );
			auto& global_address = std::get<load>(
			    global->entries.front().instructions.front().operation )
			                           .address;
			global_address.span = span;
			global_address.offset = std::numeric_limits<std::int64_t>::max();
			expect_hand_built_error( *global, span, "address offset exceeds 32 bits" );
		}

		TEST( Lift, OrdersHandBuiltLabelsAndPreservesMultipleKernels )
		{
			auto parsed = parse_module(
			    module_text( "ret; ret;" ) + "\n.visible .entry second() { ret; }" );
			ASSERT_TRUE( parsed );
			auto& kernel = parsed->entries.front();
			kernel.labels = { { "end", {}, 2 }, { "middle", {}, 1 }, { "start", {}, 0 },
			    { "alias", {}, 1 } };
			kernel.instructions.front().operation = branch{ false, { { 0 }, {} } };
			const auto lifted = lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			ASSERT_EQ( lifted->kernels.size(), 2u );
			EXPECT_EQ( describe( lifted->kernels.front() ),
			    ( std::vector<std::string>{
			        "L2", "branch L0", "L1", "L3", "return", "L0" } ) );
			EXPECT_EQ( lifted->kernels[ 1 ].name, "second" );
			EXPECT_EQ( describe( lifted->kernels[ 1 ] ),
			    ( std::vector<std::string>{ "return" } ) );
			kernel.instructions.clear();
			kernel.labels = { { "only", {}, 0 } };
			const auto empty = lift( *parsed );
			ASSERT_TRUE( empty ) << empty.error().message;
			EXPECT_EQ( describe( empty->kernels.front() ),
			    ( std::vector<std::string>{ "L0" } ) );
		}

		TEST( Lift, RejectsUnsupportedHandBuiltMemorySpaces )
		{
			const source_span span{ 31, 17 };
			auto cached = parse_module( module_text( "st.global.wb.u32 [%rd], %r;" ) );
			ASSERT_TRUE( cached ) << cached.error().message;
			auto& operation = std::get<store>(
			    cached->entries.front().instructions.front().operation );
			operation.space = memory_space::param;
			expect_hand_built_error( *cached, operation.address.base_span,
			    "cache operators on by-value call parameters are unsupported" );

			operation.access = store_access::weak;
			operation.address.window = parameter_window::entry;
			expect_hand_built_error( *cached,
			    cached->entries.front().instructions.front().opcode_span,
			    "'st.weak.param::entry.u32' does not support type .u32" );

			for ( const std::string_view body :
			    { "ld.global.nc.u32 %r, [%rd];", "st.volatile.global.u32 [%rd], %r;",
			        "ld.acquire.gpu.global.u32 %r, [%rd];" } )
			{
				auto parsed = parse_module( module_text( body ) );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				auto& instruction = parsed->entries.front().instructions.front();
				instruction.opcode_span = span;
				std::visit(
				    []( auto& op )
				    {
					    if constexpr ( requires { op.space; } )
					    {
						    op.space = memory_space::param;
					    }
				    },
				    instruction.operation );
				std::string opcode( body.substr( 0, body.find( ' ' ) ) );
				opcode.replace( opcode.find( "global" ), 6, "param" );
				expect_hand_built_error(
				    *parsed, span, "'" + opcode + "' does not support type .u32" );
			}
		}

		TEST( Lift, LowersLaunchBoundsAndChecksPerformanceDirectives )
		{
			const auto entry = []( std::string_view directives )
			{
				return ".version 9.5\n.target sm_80\n.address_size 64\n.visible "
				       ".entry kernel()\n"
				    + std::string( directives ) + "\n{\nret;\n}\n";
			};
			auto lifted
			    = lift_text( entry( ".maxntid 64, 2\n.minnctapersm 3\n.maxnreg 40" ) );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			EXPECT_EQ( lifted->kernels.front().max_threads, 128u );
			EXPECT_EQ( lifted->kernels.front().min_blocks, 3u );
			EXPECT_EQ( lifted->kernels.front().max_registers, 40u );
			lifted = lift_text( entry( ".reqntid 32, 1, 2" ) );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			EXPECT_EQ( lifted->kernels.front().max_threads, 64u );
			// ptxas ignores .minnctapersm without a thread limit.
			lifted = lift_text( entry( ".minnctapersm 3" ) );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			EXPECT_FALSE( lifted->kernels.front().max_threads );
			EXPECT_FALSE( lifted->kernels.front().min_blocks );
			const auto both = entry( ".maxntid 64\n.reqntid 64" );
			expect_error( both, both.find( ".reqntid" ), ".reqntid",
			    "'.maxntid' and '.reqntid' cannot both be specified" );
			const auto huge = entry( ".maxntid 65536, 65536" );
			expect_error( huge, huge.find( ".maxntid" ), ".maxntid",
			    "directive value is out of range" );
			const auto kernel_noreturn = entry( ".noreturn" );
			expect_error( kernel_noreturn, kernel_noreturn.find( ".noreturn" ),
			    ".noreturn", "'.noreturn' is only allowed on device functions" );
			const std::string function
			    = ".version 9.5\n.target sm_80\n.address_size 64\n"
			      ".func f()\n.maxntid 32\n{\nret;\n}\n"
			      ".visible .entry kernel()\n{\nret;\n}\n";
			expect_error( function, function.find( ".maxntid" ), ".maxntid",
			    "'.maxntid' is only allowed on kernels" );
			const std::string noreturn
			    = ".version 6.3\n.target sm_70\n.address_size 64\n"
			      ".func f()\n.noreturn\n{\ntrap;\n}\n"
			      ".visible .entry kernel()\n{\nret;\n}\n";
			expect_error( noreturn, noreturn.find( ".noreturn" ), ".noreturn",
			    "'.noreturn' requires PTX 6.4 or newer" );
			const std::string early = ".version 9.5\n.target sm_20\n.address_size 64\n"
			                          ".func f()\n.noreturn\n{\ntrap;\n}\n"
			                          ".visible .entry kernel()\n{\nret;\n}\n";
			expect_error( early, early.find( ".noreturn" ), ".noreturn",
			    "'.noreturn' requires sm_30 or newer" );
		}
	}
}
