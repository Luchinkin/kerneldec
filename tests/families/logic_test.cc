#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		constexpr std::string_view registers
		    = ".reg .b32 %a, %b, %c, %d; .reg .pred %p, %q; "
		      ".reg .b64 %x; .reg .b16 %h; .reg .u32 %u;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset
			    = text.find( offending, text.find( "{\n" ) + 2 + registers.size() );
			ASSERT_NE( offset, std::string::npos );
			EXPECT_EQ( error.span.offset, offset );
			EXPECT_EQ( error.span.length, offending.size() );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, offending, message );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			const auto text = module_text( body, version, target );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_span( lifted.error(), text, offending, message );
		}

		ir::kernel lift_kernel( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		// Evaluates bitwise IR over register values, as a CPU check of lowered lookup tables.
		std::uint64_t evaluate( const ir::kernel& kernel, ir::expression_id id,
		    const std::array<std::uint64_t, 8>& values )
		{
			const auto& expression = kernel.expressions.at( id.index );
			const auto bits = ir::bit_count( expression.type );
			const auto mask
			    = bits == 64 ? ~std::uint64_t{} : ( std::uint64_t{ 1 } << bits ) - 1;
			const auto& operation = expression.operation;
			if ( const auto* read = std::get_if<ir::variable_read>( &operation ) )
			{
				return values.at( read->variable.index ) & mask;
			}
			if ( const auto* value = std::get_if<ir::constant>( &operation ) )
			{
				return value->value & mask;
			}
			if ( const auto* value = std::get_if<ir::bitwise_not>( &operation ) )
			{
				return ~evaluate( kernel, value->value, values ) & mask;
			}
			if ( const auto* value = std::get_if<ir::bitwise_and>( &operation ) )
			{
				return evaluate( kernel, value->left, values )
				    & evaluate( kernel, value->right, values );
			}
			if ( const auto* value = std::get_if<ir::bitwise_or>( &operation ) )
			{
				return evaluate( kernel, value->left, values )
				    | evaluate( kernel, value->right, values );
			}
			if ( const auto* value = std::get_if<ir::bitwise_xor>( &operation ) )
			{
				return evaluate( kernel, value->left, values )
				    ^ evaluate( kernel, value->right, values );
			}
			if ( const auto* value = std::get_if<ir::compare>( &operation ) )
			{
				EXPECT_EQ( value->relation, ir::comparison::ne );
				return evaluate( kernel, value->left, values )
				    != evaluate( kernel, value->right, values );
			}
			ADD_FAILURE() << "unexpected lookup node " << operation.index();
			return 0;
		}

		unsigned node_count( const ir::kernel& kernel, ir::expression_id id )
		{
			const auto& operation = kernel.expressions.at( id.index ).operation;
			if ( const auto* value = std::get_if<ir::bitwise_not>( &operation ) )
			{
				return 1 + node_count( kernel, value->value );
			}
			const auto binary = [ & ]( const auto* value )
			{
				return 1 + node_count( kernel, value->left )
				    + node_count( kernel, value->right );
			};
			if ( const auto* value = std::get_if<ir::bitwise_and>( &operation ) )
			{
				return binary( value );
			}
			if ( const auto* value = std::get_if<ir::bitwise_or>( &operation ) )
			{
				return binary( value );
			}
			if ( const auto* value = std::get_if<ir::bitwise_xor>( &operation ) )
			{
				return binary( value );
			}
			return 0;
		}

		TEST( LogicDecode, RejectsMalformedLookupSyntaxAtItsSpan )
		{
			expect_parse_error( "lop3.xor.b32 %a|%p, %a, %b, %c, 1, %q;", ".xor",
			    "unsupported modifier '.xor'" );
			expect_parse_error(
			    "lop3.b32.or %a, %a, %b, %c, 1;", ".or", "unsupported modifier '.or'" );
			expect_parse_error(
			    "lop3 %a, %a, %b, %c, 1;", "lop3", "expected type in 'lop3'" );
			expect_parse_error(
			    "lop3.or.b32 %a, %a, %b, %c, 1, %q;", ",", "expected '|'" );
			expect_parse_error( "lop3.b32 %a|%p, %a, %b, %c, 1;", "|", "expected ','" );
			expect_parse_error( "lop3.b32 _, %a, %b, %c, 1;", "_",
			    "sink symbol '_' is not allowed here" );
			expect_parse_error( "lop3.and.b32 %a|_, %a, %b, %c, 1, %q;", "_",
			    "sink symbol '_' is not allowed here" );
			expect_parse_error(
			    "lop3.and.b32 %a|%p, %a, %b, %c, 1;", ";", "expected ','" );
		}

		TEST( LogicLift, EnforcesLookupTypesVersionsAndTargets )
		{
			expect_lift_error( "lop3.u32 %a, %a, %b, %c, 1;", "lop3.u32",
			    "'lop3.u32' does not support type .u32" );
			expect_lift_error( "lop3.b64 %x, %x, %x, %x, 1;", "lop3.b64",
			    "'lop3.b64' does not support type .b64" );
			expect_lift_error( "lop3.b32 %a, %a, %b, %c, 1;", "lop3.b32",
			    "'lop3.b32' requires PTX 4.3 or newer", "4.2", "sm_50" );
			expect_lift_error( "lop3.b32 %a, %a, %b, %c, 1;", "lop3.b32",
			    "'lop3.b32' requires sm_50 or newer", "9.5", "sm_35" );
			expect_lift_error( "lop3.or.b32 %a|%p, %a, %b, %c, 1, %q;", "lop3.or.b32",
			    "'lop3.or.b32' requires PTX 8.2 or newer", "8.1", "sm_80" );
			expect_lift_error( "lop3.and.b32 _|%p, %a, %b, %c, 1, %q;", "lop3.and.b32",
			    "'lop3.and.b32' requires sm_70 or newer", "9.5", "sm_61" );
			expect_lift_error(
			    "lop3.b32 %a, %h, %b, %c, 1;", "%h", "expected a 32-bit register" );
			expect_lift_error(
			    "lop3.b32 %x, %a, %b, %c, 1;", "%x", "expected a 32-bit register" );
			expect_lift_error( "lop3.or.b32 %a|%b, %a, %b, %c, 1, %q;", "%b",
			    "expected a .pred register" );
			expect_lift_error( "lop3.or.b32 %a|%p, %a, %b, %c, 1, %x;", "%x",
			    "expected a .pred register" );
		}

		TEST( LogicLift, RequiresAnIntegerLookupTableInByteRange )
		{
			constexpr std::string_view message
			    = "lop3 lookup table must be an integer constant in the range 0..255";
			expect_lift_error( "lop3.b32 %a, %a, %b, %c, 256;", "256", message );
			expect_lift_error( "lop3.b32 %a, %a, %b, %c, -1;", "-1", message );
			expect_lift_error( "lop3.b32 %a, %a, %b, %c, %d;", "%d", message );
			expect_lift_error(
			    "lop3.b32 %a, %a, %b, %c, 0f3f800000;", "0f3f800000", message );
			lift_kernel( "lop3.b32 %u, %u, %b, %c, 0xff;" );
		}

		TEST( LogicLift, LowersEveryLookupTableToAnExactMinimalBitwiseTree )
		{
			// a = 0xf0.., b = 0xcc.., c = 0xaa.. turn the result into the table in every byte.
			constexpr std::array<std::uint64_t, 8> values{
			    0xf0f0f0f0u, 0xccccccccu, 0xaaaaaaaau, 0x12345678u, 0, 0, 0, 0 };
			unsigned largest = 0;
			for ( unsigned table = 0; table < 256; ++table )
			{
				SCOPED_TRACE( table );
				const auto kernel = lift_kernel(
				    "lop3.b32 %d, %a, %b, %c, " + std::to_string( table ) + ";" );
				const auto& assigned
				    = std::get<ir::assign>( kernel.statements.back().operation );
				EXPECT_EQ( assigned.destination.index, 3u );
				EXPECT_EQ( evaluate( kernel, assigned.value, values ),
				    table * 0x01010101u );
				largest = std::max( largest, node_count( kernel, assigned.value ) );
			}
			EXPECT_LE( largest, 12u );
			const auto identity = lift_kernel( "lop3.b32 %d, %a, %b, %c, 0xcc;" );
			EXPECT_EQ( std::get<ir::variable_read>(
			               identity.expressions
			                   .at( std::get<ir::assign>(
			                       identity.statements.back().operation )
			                           .value.index )
			                   .operation )
			               .variable.index,
			    1u );
		}

		TEST( LogicLift, CombinesThePredicateAfterReadingEverySource )
		{
			const auto pair
			    = lift_kernel( "lop3.or.b32 %a|%q, %a, %b, %c, 0x80, !%q;" );
			const auto& written
			    = std::get<ir::assign_pair>( pair.statements.back().operation );
			EXPECT_EQ( written.first.index, 0u );
			EXPECT_EQ( written.second.index, 5u );
			for ( const std::uint64_t a : { 0u, 0xffffffffu } )
			{
				for ( const std::uint64_t q : { 0u, 1u } )
				{
					const std::array<std::uint64_t, 8> values{
					    a, 0xffffffffu, 0xffffffffu, 0, 0, q, 0, 0 };
					const auto d
					    = evaluate( pair, written.first_value, values );
					EXPECT_EQ( d, a );
					EXPECT_EQ( evaluate( pair, written.second_value, values ),
					    ( d != 0 || q == 0 ) ? 1u : 0u );
				}
			}

			const auto sink = lift_kernel( "lop3.and.b32 _|%p, %a, %b, %c, 0xfe, 2;" );
			const auto& flag = std::get<ir::assign>( sink.statements.back().operation );
			EXPECT_EQ( flag.destination.index, 4u );
			const std::array<std::uint64_t, 8> zero{};
			EXPECT_EQ( evaluate( sink, flag.value, zero ), 0u );
			const std::array<std::uint64_t, 8> set{ 0, 0, 1, 0, 0, 0, 0, 0 };
			EXPECT_EQ( evaluate( sink, flag.value, set ), 1u );
		}

		TEST( LogicRender, SpellsLookupTablesWithCudaBitwiseOperators )
		{
			expect_contains( emit( "lop3.b32 %d, %a, %b, %c, 0x80;" ),
			    "kd_r3 = (kd_r0 & kd_r1) & kd_r2;" );
			expect_contains( emit( "lop3.b32 %d, %a, %b, %c, 0xfe;" ),
			    "kd_r3 = (kd_r0 | kd_r1) | kd_r2;" );
			expect_contains(
			    emit( "lop3.b32 %d, %a, %b, %c, 0;" ), "kd_r3 = std::uint32_t{0u};" );
			expect_contains( emit( "lop3.b32 %d, %a, %b, %c, 255;" ),
			    "kd_r3 = std::uint32_t{4294967295u};" );
			expect_contains(
			    emit( "lop3.b32 %d, %a, %b, %c, 0x0f;" ), "kd_r3 = ~kd_r0;" );
			expect_contains( emit( "lop3.b32 %d, 5, %b, %c, 0x30;" ),
			    "kd_r3 = (~kd_r1) & std::uint32_t{5u};" );
		}
	}
}
