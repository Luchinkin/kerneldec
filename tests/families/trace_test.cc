#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace kerneldec
{
	namespace
	{
		std::expected<std::string, diagnostic> decompile(
		    std::string_view body, std::string_view target = "sm_107f" )
		{
			const auto text = ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b32 %r; .reg .b64 %x; .reg .pred %p;\n"
			    + std::string( body ) + "\n}\n";
			const auto parsed = ptx::parse_module( text );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			const auto lifted = ptx::lift( *parsed );
			if ( !lifted )
			{
				return std::unexpected( lifted.error() );
			}
			return cuda::emit_cuda( *lifted );
		}

		TEST( Trace, RendersEveryFormAsTheIdenticalInstruction )
		{
			for ( const auto& [ body, spelling ] :
			    { std::pair{ "trace.mark 0;", "asm volatile(\"trace.mark 0;\" : : " },
			        std::pair{ "trace.mark.b32 1, %r;", "\"trace.mark.b32 1, %0;\"" },
			        std::pair{ "trace.mark.b64 2, %x;", "\"trace.mark.b64 2, %0;\"" },
			        std::pair{ "trace.mark.cond 3, %p;", "trace.mark.cond 3, kd_p; }" },
			        std::pair{ "trace.mark.cond.b64 4095, !%p, %x;",
			            "trace.mark.cond.b64 4095, !kd_p, %1; }" } } )
			{
				const auto output = decompile( body );
				ASSERT_TRUE( output ) << output.error().message;
				EXPECT_NE( output->find( spelling ), std::string::npos )
				    << body << "\n"
				    << *output;
			}
		}

		TEST( Trace, RejectsLabelsLargeEventsAndOtherTargets )
		{
			const auto label = decompile( "trace.mark 1, event_label1;" );
			ASSERT_FALSE( label );
			EXPECT_EQ( label.error().message,
			    "trace.mark event labels are unsupported (CUDA C++ cannot emit the "
			    ".metadata_section they select)" );
			const auto event = decompile( "trace.mark 4096;" );
			ASSERT_FALSE( event );
			EXPECT_EQ( event.error().message,
			    "trace.mark event id must be an integer from 0 to 4095" );
			const auto target = decompile( "trace.mark 1;", "sm_120f" );
			ASSERT_FALSE( target );
			EXPECT_EQ( target.error().message, "'trace.mark' requires target sm_107f" );
		}
	}
}
