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
		std::string module_text( std::string_view body, std::string_view target = "sm_90" )
		{
			return ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b16 %h; .reg .b32 %r; .reg .f32 %f; .reg .f64 %x;\n"
			    + std::string( body ) + "\n}\n";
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

		std::string lift_error( std::string_view body, std::string_view target = "sm_90" )
		{
			const auto parsed = ptx::parse_module( module_text( body, target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_FALSE( lifted );
			return lifted ? std::string() : lifted.error().message;
		}

		TEST( Approximation, DecodesTheSpellingsOtherFamiliesLeaveOut )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "rcp.approx.ftz.f64 %x, %x;\nsqrt.approx.ftz.f32 %f, %f;\n"
			                 "ex2.approx.ftz.bf16 %h, %h;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			const auto& reciprocal
			    = std::get<ptx::hardware_approximation>( instructions[ 0 ].operation );
			EXPECT_EQ( reciprocal.function, ptx::approximation_function::reciprocal );
			EXPECT_TRUE( reciprocal.flush_subnormals );
			const auto& root
			    = std::get<ptx::hardware_approximation>( instructions[ 1 ].operation );
			EXPECT_EQ( root.function, ptx::approximation_function::square_root );
			const auto& exponential
			    = std::get<ptx::hardware_approximation>( instructions[ 2 ].operation );
			EXPECT_EQ( exponential.type.kind, ptx::type_class::brain_float );
		}

		TEST( Approximation, RendersTheIdenticalInstructionInAsm )
		{
			for ( const auto& [ body, spelling ] :
			    { std::pair{ "rcp.approx.ftz.f64 %x, %x;",
			          "asm(\"rcp.approx.ftz.f64 %0, %1;\" : \"=l\"(" },
			        std::pair{ "rsqrt.approx.ftz.f64 %x, %x;",
			            "asm(\"rsqrt.approx.ftz.f64 %0, %1;\" : \"=l\"(" },
			        std::pair{ "sqrt.approx.f32 %f, %f;",
			            "asm(\"sqrt.approx.f32 %0, %1;\" : \"=r\"(" },
			        std::pair{ "ex2.approx.f16 %h, %h;",
			            "asm(\"ex2.approx.f16 %0, %1;\" : \"=h\"(" },
			        std::pair{ "ex2.approx.f16x2 %r, %r;",
			            "asm(\"ex2.approx.f16x2 %0, %1;\" : \"=r\"(" },
			        std::pair{ "ex2.approx.ftz.bf16x2 %r, %r;",
			            "asm(\"ex2.approx.ftz.bf16x2 %0, %1;\" : \"=r\"(" } } )
			{
				EXPECT_NE( emit( body ).find( spelling ), std::string::npos )
				    << body;
			}
		}

		TEST( Approximation, ChecksTypesFtzAndTargets )
		{
			EXPECT_EQ( lift_error( "ex2.approx.ftz.f16 %h, %h;" ),
			    "'ex2.approx.ftz.f16' does not support type .f16" );
			EXPECT_EQ( lift_error( "ex2.approx.bf16 %h, %h;" ),
			    "'ex2.approx.bf16' does not support type .bf16" );
			EXPECT_EQ( lift_error( "sqrt.approx.f64 %x, %x;" ),
			    "'sqrt.approx.f64' does not support type .f64" );
			EXPECT_EQ( lift_error( "ex2.approx.ftz.bf16 %h, %h;", "sm_80" ),
			    "'ex2.approx.ftz.bf16' requires sm_90 or newer" );
		}
	}
}
