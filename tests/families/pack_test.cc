#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		constexpr std::string_view registers
		    = ".reg .b32 %a, %b, %c, %d; .reg .b64 %x; .reg .b16 %h;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset
			    = text.find( offending, text.find( "{\n" ) + registers.size() );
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

		TEST( PackDecode, ParsesConvertTypesAndTheOptionalFill )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "cvt.pack.sat.s4.s32.b32 %a, %b, %c, "
			                 "%d;\ncvt.pack.sat.u16.s32 %a, %b, %c;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			const auto& narrow
			    = std::get<ptx::convert_pack>( instructions[ 0 ].operation );
			EXPECT_EQ( narrow.bits, 4u );
			EXPECT_TRUE( narrow.is_signed );
			EXPECT_TRUE( narrow.fill );
			const auto& wide
			    = std::get<ptx::convert_pack>( instructions[ 1 ].operation );
			EXPECT_EQ( wide.bits, 16u );
			EXPECT_FALSE( wide.is_signed );
			EXPECT_FALSE( wide.fill );
			expect_parse_error( "cvt.pack.s16.s32 %a, %b, %c;", "cvt.pack.s16.s32",
			    "expected .sat in 'cvt.pack.s16.s32'" );
			expect_parse_error( "cvt.pack.sat.u32.s32 %a, %b, %c;",
			    "cvt.pack.sat.u32.s32",
			    "expected convert type in 'cvt.pack.sat.u32.s32'" );
			expect_parse_error( "cvt.pack.sat.x8.s32 %a, %b, %c;", ".x8",
			    "unsupported modifier '.x8'" );
			expect_parse_error(
			    "cvt.pack.sat.u8.s32.b32 %a, %b, %c %d;", "%d", "expected ','" );
		}

		TEST( PackLift, ChecksShapesTypesAndTargets )
		{
			expect_lift_error( "cvt.pack.sat.u8.s32 %a, %b, %c;", "cvt.pack.sat.u8.s32",
			    "'cvt.pack.sat.u8.s32' does not support type .s32" );
			expect_lift_error( "cvt.pack.sat.s16.s32.b32 %a, %b, %c, %d;",
			    "cvt.pack.sat.s16.s32.b32",
			    "'cvt.pack.sat.s16.s32.b32' does not support type .s32" );
			expect_lift_error( "cvt.pack.sat.s16.u32 %a, %b, %c;",
			    "cvt.pack.sat.s16.u32",
			    "'cvt.pack.sat.s16.u32' does not support type .u32" );
			expect_lift_error( "cvt.pack.sat.u2.s32.b32 %a, %b, %c, %d;",
			    "cvt.pack.sat.u2.s32.b32",
			    "'cvt.pack.sat.u2.s32.b32' requires sm_75 or newer", "9.5", "sm_72" );
			expect_lift_error( "cvt.pack.sat.s16.s32 %a, %b, %c;",
			    "cvt.pack.sat.s16.s32",
			    "'cvt.pack.sat.s16.s32' requires PTX 6.5 or newer", "6.4", "sm_72" );
			expect_lift_error( "cvt.pack.sat.s16.s32 %x, %b, %c;", "%x",
			    "expected a 32-bit integer or bit-size register" );
		}

		TEST( PackRender, ClampsEachSourceAndShiftsTheFill )
		{
			const auto output = emit( "cvt.pack.sat.u8.s32.b32 %a, %b, %c, 0x5a;" );
			EXPECT_NE( output.find( "255u" ), std::string::npos ) << output;
			EXPECT_NE( output.find( "<< 16" ), std::string::npos ) << output;
			EXPECT_EQ( output.find( "asm" ), std::string::npos ) << output;
		}
	}
}
