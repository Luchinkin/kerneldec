#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <variant>

namespace kerneldec
{
	namespace
	{
		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b32 %a, %b; .reg .b64 %x, %y; .reg .f32 %f;\n"
			    + std::string( body ) + "\n}\n";
		}

		void expect_error( const diagnostic& error, const std::string& text,
		    std::string_view context, std::string_view token, std::string_view message )
		{
			EXPECT_EQ( error.message, message ) << text;
			const auto found = text.rfind( context );
			ASSERT_NE( found, std::string::npos );
			EXPECT_EQ( error.span.offset, found + context.find( token ) ) << text;
			EXPECT_EQ( error.span.length, token.size() ) << text;
		}

		void expect_lift_error( const std::string& text, std::string_view context,
		    std::string_view message, std::string_view token = {} )
		{
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_error( lifted.error(), text, context,
			    token.empty() ? context : token, message );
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

		TEST( Stack, DecodesAllocaWithOptionalAlignment )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "alloca.u64 %x, %y;\nalloca.u32 %a, 64, 16;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			const auto& wide
			    = std::get<ptx::stack_allocation>( instructions[ 0 ].operation );
			EXPECT_EQ( wide.type,
			    ( ptx::scalar_type{ ptx::type_class::unsigned_integer, 64 } ) );
			EXPECT_FALSE( wide.alignment );
			const auto& narrow
			    = std::get<ptx::stack_allocation>( instructions[ 1 ].operation );
			ASSERT_TRUE( narrow.alignment );
			EXPECT_EQ( std::get<ptx::immediate>( narrow.alignment->value ).value, 16u );
			EXPECT_EQ( std::get<ptx::immediate>( narrow.size.value ).value, 64u );
		}

		TEST( Stack, RendersAllocaAsALocalWindowAddress )
		{
			const auto output = emit( "alloca.u64 %x, %y, 8;\nalloca.u32 %a, 12;" );
			EXPECT_NE(
			    output.find( "#if defined(_MSC_VER)\n#include <malloc.h>\n#else\n"
			                 "#include <alloca.h>\n#endif\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find( "kd_r2 = static_cast<std::uint64_t>("
			                        "__cvta_generic_to_local(alloca(kd_r3)));" ),
			    std::string::npos )
			    << output;
			EXPECT_NE(
			    output.find( "kd_r0 = static_cast<std::uint32_t>("
			                 "__cvta_generic_to_local(alloca(std::uint32_t{12u})));" ),
			    std::string::npos )
			    << output;
			EXPECT_EQ( emit( "ret;" ).find( "alloca" ), std::string::npos );
		}

		TEST( Stack, RendersAlignmentsAbove16AsTheIdenticalInstruction )
		{
			const auto output
			    = emit( "alloca.u64 %x, %y, 32;\nalloca.u32 %a, 12, 8388608;" );
			EXPECT_NE(
			    output.find( "asm volatile(\"alloca.u64 %0, %1, 32;\" : \"=l\"(kd_r2) "
			                 ": \"l\"(kd_r3) : \"memory\")" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find( "asm volatile(\"alloca.u32 %0, %1, 8388608;\" : "
			                        "\"=r\"(kd_r0) : \"r\"(std::uint32_t{12u}) : "
			                        "\"memory\")" ),
			    std::string::npos )
			    << output;
		}

		TEST( Stack, RejectsAllocaFormsWithoutAnExactSpelling )
		{
			for ( const std::string_view alignment : { "3", "12", "0" } )
			{
				const auto body
				    = "alloca.u64 %x, %y, " + std::string( alignment ) + ";";
				expect_lift_error( module_text( body ), body,
				    "alloca alignment must be a power of two of at most 2^23",
				    alignment );
			}
			expect_lift_error( module_text( "alloca.u64 %x, %y, 16777216;" ),
			    "16777216", "alloca alignment must be a power of two of at most 2^23" );
			expect_lift_error( module_text( "alloca.u64 %x, %y, 4294967296;" ),
			    "4294967296",
			    "alloca alignment must be a power of two of at most 2^23" );
			expect_lift_error( module_text( "alloca.u64 %x, %y, 0f41000000;" ),
			    "0f41000000",
			    "alloca alignment must be a power of two of at most 2^23" );
			expect_lift_error( module_text( "alloca.b64 %x, %y;" ), "alloca.b64",
			    "'alloca.b64' does not support type .b64" );
			expect_lift_error( module_text( "alloca.u64 %x, %a;" ), "%a",
			    "expected a 64-bit integer or bit-size register" );
			expect_lift_error( module_text( "alloca.u64 %x, %y;", "7.2" ), "alloca.u64",
			    "'alloca.u64' requires PTX 7.3 or newer" );
			expect_lift_error( module_text( "alloca.u64 %x, %y;", "9.5", "sm_50" ),
			    "alloca.u64", "'alloca.u64' requires sm_52 or newer" );
		}

		TEST( Stack, RendersStackPointerInstructionsAsTheIdenticalInstruction )
		{
			const auto output = emit( "stacksave.u64 %x;\nalloca.u64 %y, "
			                          "%x;\nstackrestore.u64 %x;\nstacksave.u32 "
			                          "%a;\nstackrestore.u32 %a;" );
			EXPECT_NE( output.find( "asm volatile(\"stacksave.u64 %0;\" : \"=l\"(" ),
			    std::string::npos );
			EXPECT_NE(
			    output.find( "asm volatile(\"stackrestore.u64 %0;\" : : \"l\"(" ),
			    std::string::npos );
			EXPECT_NE( output.find( "asm volatile(\"stacksave.u32 %0;\" : \"=r\"(" ),
			    std::string::npos );
			EXPECT_NE(
			    output.find( "asm volatile(\"stackrestore.u32 %0;\" : : \"r\"(" ),
			    std::string::npos );
			expect_lift_error( module_text( "stacksave.u64 %x;", "9.5", "sm_50" ),
			    "stacksave.u64", "'stacksave.u64' requires sm_52 or newer" );
			expect_lift_error( module_text( "stackrestore.s64 %x;" ),
			    "stackrestore.s64", "'stackrestore.s64' does not support type .s64" );
		}
	}
}
