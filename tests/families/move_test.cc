#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		constexpr std::string_view registers
		    = ".reg .b32 %a, %b; .reg .b64 %x; .reg .b16 %h, %g, %k, %m; "
		      ".reg .b8 %byte; .reg .f32 %f; .reg .f64 %w;\n";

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

		ir::kernel lift_kernel( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body, bool readable = false )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, { .readable = readable } );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		template <typename Node>
		const Node& node( const ir::kernel& kernel, ir::expression_id id )
		{
			const auto* value
			    = std::get_if<Node>( &kernel.expressions.at( id.index ).operation );
			EXPECT_NE( value, nullptr );
			return *value;
		}

		constexpr std::string_view index_registers
		    = ".reg .b32 %r<5>;\n.reg .b64 %rd1;\n.reg .pred %p<2>;\n";
		constexpr std::string_view split_registers
		    = ".reg .b32 %r<6>;\n.reg .b64 %rd1;\n.reg .pred %p<2>;\n";
		constexpr std::string_view wide_registers
		    = ".reg .b32 %r<4>;\n.reg .b64 %rd<7>;\n.reg .pred %p<2>;\n";
		constexpr std::string_view twin_registers
		    = ".reg .b32 %r<9>;\n.reg .b64 %rd1;\n.reg .pred %p<3>;\n";

		std::string kernel_text(
		    std::string_view registers, std::string_view body, bool readable = true )
		{
			const auto text = ".version 9.5\n.target sm_80\n.address_size 64\n"
			                  ".visible .entry kernel(.param .u64 out)\n{\n"
			    + std::string( registers ) + std::string( body ) + "}\n";
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, { .readable = readable } );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		std::string_view line_containing( std::string_view text, std::string_view needle )
		{
			const auto at = text.find( needle );
			if ( at == std::string_view::npos )
			{
				return {};
			}
			const auto begin = text.rfind( '\n', at );
			const auto start = begin == std::string_view::npos ? 0 : begin + 1;
			const auto end = text.find( '\n', at );
			return text.substr(
			    start, ( end == std::string_view::npos ? text.size() : end ) - start );
		}

		std::size_t count_of( std::string_view text, std::string_view needle )
		{
			std::size_t count = 0;
			for ( auto at = text.find( needle ); at != std::string_view::npos;
			    at = text.find( needle, at + needle.size() ) )
			{
				++count;
			}
			return count;
		}

		TEST( MoveDecode, ParsesPackAndUnpackVectors )
		{
			expect_parse_error( "mov.b32 {%h, %g, %byte}, %a;", "{%h, %g, %byte}",
			    "expected 2 or 4 vector elements" );
			expect_parse_error( "mov.b64 {%h, %g, %k, %m, %h}, %x;",
			    "{%h, %g, %k, %m, %h", "expected 2 or 4 vector elements" );
			expect_parse_error(
			    "mov.b32 %a, {%h, _};", "_", "sink symbol '_' is not allowed here" );
			expect_parse_error( "mov.b32 {%h %g}, %a;", "%g", "expected '}'" );
			expect_parse_error(
			    "mov.b32.ftz %a, %b;", ".ftz", "unsupported modifier '.ftz'" );
			const auto parsed = ptx::parse_module(
			    module_text( "mov.b32 %a, {%h, %g};\nmov.b64 {_, %b}, 1.5;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			EXPECT_EQ(
			    std::get<ptx::move_pack>( instructions[ 0 ].operation ).source.count,
			    2 );
			const auto& unpacked
			    = std::get<ptx::move_unpack>( instructions[ 1 ].operation );
			EXPECT_TRUE( unpacked.destination.elements[ 0 ].sink() );
			EXPECT_FALSE( unpacked.destination.elements[ 1 ].sink() );
		}

		TEST( MoveDecode, RequiresTwoVectorsOfTheDeclaredWidth )
		{
			expect_parse_error(
			    "mov.v2.b32 %a, {%b,%a};", "%a", "expected a vector destination" );
			expect_parse_error(
			    "mov.v2.b32 {%a,%b}, %f;", "%f", "expected a vector source" );
			expect_parse_error(
			    "mov.v4.u32 {%a,%b,%a,%b}, 47;", "47", "expected a vector source" );
			expect_parse_error(
			    "mov.v2.u32 {%a,%b}, %tid;", "%tid", "expected 2 vector elements" );
			expect_parse_error( "mov.v4.u32 {%a,%b,%a,%b}, %tid.x;", "%tid.x",
			    "expected a vector source" );
			expect_parse_error( "mov.v2.u32 {%a,%b}, {%laneid.x,%b};", "%laneid.x",
			    "special register '%laneid' has no components" );
			expect_parse_error( "mov.b64 %x, {%perctamemorysize,%b};",
			    "%perctamemorysize",
			    "unsupported special register '%perctamemorysize'" );
			expect_parse_error( "mov.v4.u32.ftz {%a,%b,%a,%b}, %tid;", ".ftz",
			    "unsupported modifier '.ftz'" );
			expect_parse_error( "mov.v4.b16 {%h,%g}, {%h,%g,%k,%m};", "{%h,%g}",
			    "expected 4 vector elements" );
			expect_parse_error( "mov.v2.b32 {%a,%b}, {%b,%a,%a};", "{%b,%a,%a",
			    "expected 2 vector elements" );
			expect_parse_error( ".reg .v4 .b32 %vec<1>; mov.v2.b32 {%a,%b}, %vec0;",
			    "%vec0", "expected 2 vector elements" );
			for ( const auto body :
			    { "mov.v2.b16 {%h,%g}, {_,%g};", "mov.v2.u32 {%a,%b}, {%a,_};",
			        "mov.v2.f32 {%a,%b}, {_,%b};", "mov.v2.b64 {%x,%w}, {%w,_};" } )
			{
				expect_parse_error(
				    body, "_", "sink symbol '_' is not allowed here" );
			}
		}

		TEST( MoveLift, ChecksVectorTypesTargetsAndDiscardedLanes )
		{
			expect_lift_error( "mov.v2.b8 {%byte,%byte}, {%byte,%byte};", "mov.v2.b8",
			    "'mov.v2.b8' does not support type .b8" );
			expect_lift_error( "mov.v2.f16 {%h,%g}, {%g,%h};", "mov.v2.f16",
			    "'mov.v2.f16' does not support type .f16" );
			expect_lift_error( "mov.v2.pred {%a,%b}, {%b,%a};", "mov.v2.pred",
			    "'mov.v2.pred' does not support type .pred" );
			expect_lift_error( "mov.v4.b64 {%x,%w,%x,%w}, {%w,%x,%w,%x};", "mov.v4.b64",
			    "'mov.v4.b64' does not support type .b64" );
			expect_lift_error( "mov.v2.f64 {%x,%w}, {%w,%x};", "mov.v2.f64",
			    "'mov.v2.f64' requires sm_13 or newer", "2.3", "sm_12" );
			expect_lift_error(
			    "mov.v2.b32 {_,%a}, {%h,%b};", "%h", "expected a 32-bit register" );
			expect_lift_error( "mov.v2.u32 {%a,%b}, {%f,%f};", "%f",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error( "mov.v2.b32 {%a,%b}, {1,1.5};", "1.5",
			    "cannot mix integer and floating-point vector elements" );
			expect_lift_error( "mov.v2.b32 {%a,%b}, {1.5,2.5};", "{1.5,2.5}",
			    "vector literals do not match the instruction type" );
			expect_lift_error( "mov.v2.b32 {%a,%b}, {_,1};", "{_,1}",
			    "cannot infer vector type from a leading sink and integer literals" );
			for ( const auto body :
			    { "mov.v2.b32 {_,_}, {%a,%b};", "mov.v2.b32 {%a,%b}, {_,_};" } )
			{
				expect_lift_error(
				    body, "{_,_}", "expected at least one register in the vector" );
			}
		}

		TEST( MoveLift, ChecksSpecialLanesEvenWhenDiscarded )
		{
			expect_lift_error( "mov.v4.f32 {%a,%b,%a,%b}, %tid;", "%tid",
			    "'mov' does not support type .f32" );
			expect_lift_error( "mov.v2.b32 {_,%b}, {%clock64,%a};", "%clock64",
			    "'mov' does not support type .b32" );
			expect_lift_error( "mov.v4.b32 {%a,_,_,_}, %clusterid;", "%clusterid",
			    "'mov' requires PTX 7.8 or newer", "7.7" );
			expect_lift_error( "mov.b64 %x, {%aggr_smem_size,%a};", "%aggr_smem_size",
			    "'mov' requires sm_90 or newer" );
			expect_lift_error( "mov.v2.b32 {_,%b}, {%clusterid.x,%a};", "%clusterid.x",
			    "'mov' requires sm_90 or newer" );
			expect_lift_error( "mov.v2.u32 {%a,_}, {%tid.x,47};", "47",
			    "cannot mix special registers and literals in a vector" );
			expect_lift_error( "mov.b64 %x, {1,%laneid};", "%laneid",
			    "cannot mix special registers and literals in a vector" );
			expect_lift_error( "mov.b64 %x, {%tid.x,%tid.y,%tid.z,%tid.w};", "%tid.x",
			    "special-register pack elements require at least 32 bits" );
			expect_lift_error( "mov.v4.u32 {_,_,_,_}, %tid;", "{_,_,_,_}",
			    "expected at least one register in the vector" );
		}

		TEST( MoveLift, CopiesNamedAndMixedSpecialRegistersInComponentOrder )
		{
			const auto kernel = lift_kernel( "mov.v4.s32 {%a,_,%a,%b}, %ntid;"
			                                 "mov.v2.b32 {%b,%a}, {%laneid,%b};" );
			const auto& whole
			    = std::get<ir::assign_elements>( kernel.statements.front().operation );
			ASSERT_EQ( whole.count, 3 );
			EXPECT_EQ( whole.destinations[ 0 ].index, whole.destinations[ 1 ].index );
			const auto& first = node<ir::builtin_read>( kernel, whole.values[ 0 ] );
			EXPECT_EQ( first.kind, ir::builtin::block_dimension );
			EXPECT_EQ( first.component, ir::dimension::x );
			EXPECT_EQ( node<ir::builtin_read>( kernel, whole.values[ 1 ] ).component,
			    ir::dimension::z );
			EXPECT_EQ( node<ir::constant>( kernel, whole.values[ 2 ] ).value, 0u );
			const auto& mixed
			    = std::get<ir::assign_elements>( kernel.statements.back().operation );
			ASSERT_EQ( mixed.count, 2 );
			EXPECT_TRUE( mixed.snapshot );
			EXPECT_EQ( node<ir::builtin_read>( kernel, mixed.values[ 0 ] ).kind,
			    ir::builtin::lane_index );
			EXPECT_EQ(
			    node<ir::variable_read>( kernel, mixed.values[ 1 ] ).variable.index,
			    mixed.destinations[ 0 ].index );

			const auto legacy = lift_kernel( "mov.v4.u16 {_,%g,_,_}, %ntid;" );
			const auto value
			    = std::get<ir::assign>( legacy.statements.back().operation ).value;
			const auto truncated = node<ir::truncate>( legacy, value ).value;
			EXPECT_EQ( node<ir::builtin_read>( legacy, truncated ).component,
			    ir::dimension::y );
		}

		TEST( MoveLift, PreservesVectorLaneOrderAndLiteralBits )
		{
			const auto whole = lift_kernel( ".reg .v2 .b32 %v,%w2; "
			                                "mov.v2.u32 %v,%w2; mov.b32 %a,%v.y;" );
			const auto& pair
			    = std::get<ir::assign_elements>( whole.statements.front().operation );
			ASSERT_EQ( pair.count, 2 );
			EXPECT_EQ(
			    node<ir::variable_read>( whole, pair.values[ 1 ] ).variable.index,
			    13u );
			const auto& read
			    = std::get<ir::assign>( whole.statements.back().operation );
			EXPECT_EQ( node<ir::variable_read>( whole, read.value ).variable.index,
			    pair.destinations[ 1 ].index );
			const auto copied
			    = lift_kernel( ".reg .v4 .b32 %v; mov.v4.b32 {%a,_,%a,%b}, %v;" );
			const auto& elements
			    = std::get<ir::assign_elements>( copied.statements.back().operation );
			ASSERT_EQ( elements.count, 3 );
			EXPECT_EQ( elements.destinations[ 0 ].index, 0u );
			EXPECT_EQ( elements.destinations[ 1 ].index, 0u );
			EXPECT_EQ( elements.destinations[ 2 ].index, 1u );
			EXPECT_EQ(
			    node<ir::variable_read>( copied, elements.values[ 1 ] ).variable.index,
			    12u );
			const auto mixed = lift_kernel(
			    "mov.v4.b32 {%a,%b,%a,%b}, {_,%b,0d3ff0000011223344,%a};" );
			const auto& lanes
			    = std::get<ir::assign_elements>( mixed.statements.back().operation );
			EXPECT_EQ( node<ir::constant>( mixed, lanes.values[ 0 ] ).value, 0u );
			EXPECT_EQ(
			    node<ir::constant>( mixed, lanes.values[ 2 ] ).value, 0x11223344u );
			const auto single = lift_kernel( "mov.v2.f32 {_,%f}, {1.5,0.1};" );
			const auto& value
			    = std::get<ir::assign>( single.statements.back().operation );
			EXPECT_EQ( node<ir::constant>( single, value.value ).value, 0x3dcccccdu );
		}

		TEST( MoveRender, SwapsReadBeforeWritingInBothOutputModes )
		{
			const auto swap = "mov.v2.b32 {%a,%b}, {%b,%a};";
			expect_contains( emit( swap ),
			    "{ const auto kd_v1 = kd_r0; kd_r0 = kd_r1; kd_r1 = kd_v1; }" );
			expect_contains(
			    emit( swap, true ), "{ const auto kd_v1 = a; a = b; b = kd_v1; }" );
			expect_contains( emit( ".reg .v4 .b32 %v; mov.v4.b32 %v, "
			                       "{%v.y,%v.z,%v.w,%v.x};",
			                     true ),
			    "const auto kd_v3 = v_x; v_x = v_y; v_y = kd_v1; v_z = kd_v2; "
			    "v_w = kd_v3;" );
		}

		TEST( MoveLift, EnforcesPackShapesAndFloatTypes )
		{
			expect_lift_error( "mov.u32 %a, {%h, %g};", "mov.u32",
			    "'mov.u32' does not support type .u32" );
			expect_lift_error( "mov.b16 {%byte, %byte, %byte, %byte}, %h;",
			    "{%byte, %byte, %byte, %byte}", "expected 2 vector elements" );
			expect_lift_error(
			    "mov.b32 {%h, %a}, %a;", "%a", "expected a 16-bit register" );
			expect_lift_error(
			    "mov.b64 %x, {%a, %h};", "%h", "expected a 32-bit register" );
			expect_lift_error( "mov.b32 {_, _}, %a;", "{_, _}",
			    "expected at least one register in the vector" );
			expect_lift_error(
			    "mov.b32 {%h, %g}, %x;", "%x", "expected a 32-bit register" );
			expect_lift_error( "mov.f32 %f, 1;", "1",
			    "integer literals cannot be used as floating-point operands" );
			expect_lift_error( "mov.f64 %w, %f;", "%f",
			    "expected a 64-bit floating-point or bit-size register" );
			expect_lift_error(
			    "mov.f16 %h, %g;", "mov.f16", "'mov.f16' does not support type .f16" );
			expect_lift_error( "mov.f64 %w, 1.5;", "mov.f64",
			    "'mov.f64' requires sm_13 or newer", "2.3", "sm_12" );
			for ( const auto body : { "mov.f32 %f, %a;", "mov.b64 %x, {%f, %a};",
			          "mov.b64 {%f, _}, %x;", "mov.b32 {%h, %h}, %a;" } )
			{
				SCOPED_TRACE( body );
				EXPECT_FALSE( lift_kernel( body ).statements.empty() );
			}
		}

		TEST( MoveLift, PacksSpecialAndLiteralSourcesLittleEndian )
		{
			for ( const auto body :
			    { ".reg .b128 %q; mov.b128 %q,%ntid;",
			        ".reg .b128 %q; mov.b128 %q,{%ntid.x,%ntid.y,%ntid.z,%ntid.w};" } )
			{
				SCOPED_TRACE( body );
				const auto kernel = lift_kernel( body );
				const auto value
				    = std::get<ir::assign>( kernel.statements.back().operation )
				          .value;
				const auto& wide = node<ir::wide_pack>( kernel, value );
				const auto& high = node<ir::bitwise_or>( kernel, wide.halves[ 1 ] );
				const auto z = node<ir::zero_extend>( kernel, high.left ).value;
				EXPECT_EQ( node<ir::builtin_read>( kernel, z ).component,
				    ir::dimension::z );
				const auto w = node<ir::shift_left>( kernel, high.right ).value;
				EXPECT_EQ( node<ir::constant>(
				               kernel, node<ir::zero_extend>( kernel, w ).value )
				               .value,
				    0u );
			}
			const auto packed = lift_kernel( "mov.b64 %x,{%ntid.x,%b};" );
			const auto value
			    = std::get<ir::assign>( packed.statements.back().operation ).value;
			const auto& pair = node<ir::bitwise_or>( packed, value );
			const auto low = node<ir::zero_extend>( packed, pair.left ).value;
			EXPECT_EQ( node<ir::builtin_read>( packed, low ).kind,
			    ir::builtin::block_dimension );
			const auto high = node<ir::shift_left>( packed, pair.right ).value;
			EXPECT_EQ( node<ir::variable_read>(
			               packed, node<ir::zero_extend>( packed, high ).value )
			               .variable.index,
			    1u );

			const auto literals = lift_kernel( ".reg .b128 %q; mov.b128 %q,{1,2};"
			                                   "mov.b64 %x,{0f3f800000,0f40000000};" );
			const auto& wide = node<ir::wide_pack>( literals,
			    std::get<ir::assign>( literals.statements.front().operation ).value );
			EXPECT_EQ( node<ir::constant>( literals, wide.halves[ 0 ] ).value, 1u );
			EXPECT_EQ( node<ir::constant>( literals, wide.halves[ 1 ] ).value, 2u );
			const auto& bits = node<ir::bitwise_or>( literals,
			    std::get<ir::assign>( literals.statements.back().operation ).value );
			EXPECT_EQ( node<ir::constant>( literals,
			               node<ir::zero_extend>( literals, bits.left ).value )
			               .value,
			    0x3f800000u );
			const auto mixed = lift_kernel( "mov.b32 %a,{%h,-1};" );
			const auto& bits32 = node<ir::bitwise_or>( mixed,
			    std::get<ir::assign>( mixed.statements.back().operation ).value );
			const auto upper = node<ir::shift_left>( mixed, bits32.right ).value;
			EXPECT_EQ(
			    node<ir::constant>( mixed, node<ir::zero_extend>( mixed, upper ).value )
			        .value,
			    0xffffu );
			expect_lift_error( "mov.b64 %x, {1.0,2.0};", "1.0",
			    "floating-point literal does not match the 32-bit operand size" );
		}

		TEST( MoveLift, WideScalarMovesExtendOnlyIntegerLiterals )
		{
			const auto kernel
			    = lift_kernel( ".reg .b128 %q,%p; mov.b128 %q,-1; mov.b128 %p,%q;" );
			const auto& literal
			    = std::get<ir::assign>( kernel.statements.front().operation );
			const auto& wide = node<ir::wide_pack>( kernel, literal.value );
			EXPECT_EQ( node<ir::constant>( kernel, wide.halves[ 0 ] ).value,
			    0xffffffffffffffffull );
			EXPECT_EQ( node<ir::constant>( kernel, wide.halves[ 1 ] ).value, 0u );
			const auto& copy
			    = std::get<ir::assign>( kernel.statements.back().operation );
			EXPECT_EQ( node<ir::variable_read>( kernel, copy.value ).variable.index,
			    literal.destination.index );
			expect_lift_error( ".reg .b128 %q; mov.b128 %q,0f3f800000;", "0f3f800000",
			    "floating-point literal does not match the 128-bit operand size" );
			expect_lift_error(
			    ".reg .b128 %q; mov.b128 %q,%x;", "%x", "expected a 128-bit register" );
			expect_lift_error( ".reg .b128 %q; mov.b128 %q,1;", "mov.b128",
			    "'mov.b128' requires PTX 8.3 or newer", "8.2" );
			expect_lift_error( ".reg .b128 %q; mov.b128 %q,%q;", "mov.b128",
			    "'mov.b128' requires sm_70 or newer", "9.5", "sm_61" );
			expect_lift_error(
			    "mov.b128 {%x,%x},47;", "47", "expected a .b128 register" );
		}

		TEST( MoveLift, PacksAndUnpacksWithShiftsInElementOrder )
		{
			const auto packed
			    = lift_kernel( "mov.b32 %a, {%byte, %byte, %byte, %byte};" );
			const auto& assigned
			    = std::get<ir::assign>( packed.statements.back().operation );
			const auto& top = node<ir::bitwise_or>( packed, assigned.value );
			const auto& shift = node<ir::shift_left>( packed, top.right );
			EXPECT_EQ( node<ir::constant>( packed, shift.amount ).value, 24u );

			const auto unpacked = lift_kernel( "mov.b64 {%h, %g, %k, %m}, %x;" );
			const auto& elements
			    = std::get<ir::assign_elements>( unpacked.statements.back().operation );
			ASSERT_EQ( elements.count, 4 );
			EXPECT_EQ( elements.destinations[ 3 ].index, 6u );
			const auto& last = node<ir::truncate>( unpacked, elements.values[ 3 ] );
			EXPECT_EQ(
			    node<ir::constant>( unpacked,
			        node<ir::shift_right_logical>( unpacked, last.value ).amount )
			        .value,
			    48u );

			const auto single = lift_kernel( "mov.b32 {_, %g}, 0f3F800000;" );
			const auto& high
			    = std::get<ir::assign>( single.statements.back().operation );
			EXPECT_EQ( high.destination.index, 4u );
			const auto& value = node<ir::truncate>( single, high.value );
			EXPECT_EQ( node<ir::constant>( single,
			               node<ir::shift_right_logical>( single, value.value ).value )
			               .value,
			    0x3f800000u );

			const auto rounded = lift_kernel( "mov.f32 %f, 0.1;" );
			EXPECT_EQ(
			    node<ir::constant>( rounded,
			        std::get<ir::assign>( rounded.statements.back().operation ).value )
			        .value,
			    0x3dcccccdu );
		}

		TEST( MoveRender, WritesUnpackedElementsInOrder )
		{
			expect_contains( emit( "mov.b64 {%a, %b}, %x;" ),
			    "{ kd_r0 = static_cast<std::uint32_t>(kd_r2); kd_r1 = "
			    "static_cast<std::uint32_t>(kd_r2 >> 32u); };" );
			expect_contains( emit( "mov.b32 %a, {%h, %g};" ),
			    "kd_r0 = static_cast<std::uint32_t>(kd_r3) | "
			    "(static_cast<std::uint32_t>(kd_r4) "
			    "<< 16u);" );
			expect_contains( emit( "mov.f64 %w, 1.5;" ),
			    "kd_r9 = std::uint64_t{4609434218613702656ull};" );
		}

		// PTX ISA 9.7.10.4: .b128 packs and unpacks need a .b128 register.
		TEST( MoveLift, RequiresB128RegistersForB128Packs )
		{
			expect_lift_error(
			    "mov.b128 {%x, %x}, %w;", "%w", "expected a 128-bit register" );
			expect_lift_error(
			    "mov.b128 %w, {%x, %x};", "%w", "expected a 128-bit register" );
		}

		TEST( ReadableIndices, NamesEachProvenLinearIndexAfterItsAxis )
		{
			const auto x = kernel_text( index_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ntid.x;\n"
			    "mov.u32 %r2, %ctaid.x;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mad.lo.s32 %r4, %r1, %r2, %r3;\n"
			    "setp.ge.u32 %p1, %r4, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %r4;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_TRUE( line_containing( x, "index_x = " ).contains( "threadIdx.x" ) )
			    << x;
			EXPECT_EQ( count_of( x, "index_x" ), 3u ) << x;

			const auto y = kernel_text( split_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %tid.y;\n"
			    "mov.u32 %r2, %ntid.y;\n"
			    "mov.u32 %r3, %ctaid.y;\n"
			    "mul.lo.s32 %r4, %r2, %r3;\n"
			    "add.s32 %r5, %r1, %r4;\n"
			    "setp.ge.u32 %p1, %r5, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %r5;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_TRUE( line_containing( y, "index_y = " ).contains( "threadIdx.y" ) )
			    << y;
			EXPECT_EQ( count_of( y, "index_y" ), 3u ) << y;

			const auto z = kernel_text( index_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ctaid.z;\n"
			    "mov.u32 %r2, %ntid.z;\n"
			    "mov.u32 %r3, %tid.z;\n"
			    "mad.lo.s32 %r4, %r1, %r2, %r3;\n"
			    "setp.ge.u32 %p1, %r4, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %r4;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_TRUE( line_containing( z, "index_z = " ).contains( "threadIdx.z" ) )
			    << z;
			EXPECT_EQ( count_of( z, "index_z" ), 3u ) << z;
		}

		// `vector_add_u32` widens all three inputs before computing the index.
		TEST( ReadableIndices, NamesAZeroExtendedLinearIndex )
		{
			const auto text = kernel_text( wide_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ctaid.x;\n"
			    "mov.u32 %r2, %ntid.x;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mul.wide.u32 %rd2, %r1, %r2;\n"
			    "cvt.u64.u32 %rd3, %r3;\n"
			    "add.s64 %rd4, %rd2, %rd3;\n"
			    "setp.ge.u64 %p1, %rd4, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "mul.wide.u32 %rd5, %r3, 4;\n"
			    "add.s64 %rd6, %rd4, %rd5;\n"
			    "st.global.u32 [%rd6], 7;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_TRUE(
			    line_containing( text, "index_x = " ).contains( "threadIdx.x" ) )
			    << text;
			EXPECT_EQ( count_of( text, "index_x" ), 3u ) << text;
		}

		TEST( ReadableIndices, KeepsRegisterNamesForUnprovenSums )
		{
			const auto mixed = kernel_text( index_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ntid.x;\n"
			    "mov.u32 %r2, %ctaid.y;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mad.lo.s32 %r4, %r1, %r2, %r3;\n"
			    "setp.ge.u32 %p1, %r4, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %r4;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_EQ( count_of( mixed, "index_" ), 0u ) << mixed;
			expect_contains( mixed, "threadIdx.x" );

			const auto offset = kernel_text( split_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ntid.x;\n"
			    "mov.u32 %r2, %ctaid.x;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mad.lo.s32 %r4, %r1, %r2, %r3;\n"
			    "add.s32 %r5, %r4, 16;\n"
			    "setp.ge.u32 %p1, %r5, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %r5;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_EQ( count_of( offset, "index_" ), 0u ) << offset;
			expect_contains( offset, "threadIdx.x" );

			const auto signed_thread = kernel_text( wide_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ctaid.x;\n"
			    "mov.u32 %r2, %ntid.x;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mul.wide.u32 %rd2, %r1, %r2;\n"
			    "cvt.s64.s32 %rd3, %r3;\n"
			    "add.s64 %rd4, %rd2, %rd3;\n"
			    "setp.ge.u64 %p1, %rd4, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "mul.wide.u32 %rd5, %r3, 4;\n"
			    "add.s64 %rd6, %rd4, %rd5;\n"
			    "st.global.u32 [%rd6], 7;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_EQ( count_of( signed_thread, "index_" ), 0u ) << signed_thread;
			expect_contains( signed_thread, "threadIdx.x" );

			const auto rewritten = kernel_text( index_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ntid.x;\n"
			    "mov.u32 %r2, %ctaid.x;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mad.lo.s32 %r4, %r1, %r2, %r3;\n"
			    "setp.ge.u32 %p1, %r4, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %r4;\n"
			    "mov.u32 %r4, 7;\n"
			    "st.global.u32 [%rd1+4], %r4;\n"
			    "st.global.u32 [%rd1+8], %r4;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_EQ( count_of( rewritten, "index_" ), 0u ) << rewritten;
			expect_contains( rewritten, "threadIdx.x" );
		}

		TEST( ReadableIndices, KeepsSourceNamesOfProvenIndices )
		{
			const auto text = kernel_text( ".reg .b32 %base, %extent, %lane, %linear;\n"
			                               ".reg .b64 %rd1;\n.reg .pred %p<2>;\n",
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %base, %ntid.x;\n"
			    "mov.u32 %extent, %ctaid.x;\n"
			    "mov.u32 %lane, %tid.x;\n"
			    "mad.lo.s32 %linear, %base, %extent, %lane;\n"
			    "setp.ge.u32 %p1, %linear, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %linear;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_TRUE(
			    line_containing( text, "linear = " ).contains( "threadIdx.x" ) )
			    << text;
			EXPECT_EQ( count_of( text, "index_" ), 0u ) << text;
		}

		TEST( ReadableIndices, KeepsRegisterNamesForCollidingNames )
		{
			const auto twice = kernel_text( twin_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ntid.x;\n"
			    "mov.u32 %r2, %ctaid.x;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mad.lo.s32 %r4, %r1, %r2, %r3;\n"
			    "mov.u32 %r5, %ntid.x;\n"
			    "mov.u32 %r6, %ctaid.x;\n"
			    "mov.u32 %r7, %tid.x;\n"
			    "mad.lo.s32 %r8, %r5, %r6, %r7;\n"
			    "setp.ge.u32 %p1, %r4, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %r4;\n"
			    "setp.ge.u32 %p2, %r8, 1024;\n"
			    "@%p2 bra BB0_2;\n"
			    "st.global.u32 [%rd1+4], %r8;\n"
			    "BB0_2:\n"
			    "ret;\n" );
			EXPECT_EQ( count_of( twice, "index_x" ), 3u ) << twice;
			EXPECT_EQ( count_of( twice, "threadIdx.x" ), 2u ) << twice;

			const auto named = kernel_text( ".reg .b32 %index_x, %r<5>;\n"
			                                ".reg .b64 %rd1;\n.reg .pred %p<2>;\n",
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ntid.x;\n"
			    "mov.u32 %r2, %ctaid.x;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mad.lo.s32 %r4, %r1, %r2, %r3;\n"
			    "setp.ge.u32 %p1, %r4, 1024;\n"
			    "@%p1 bra BB0_2;\n"
			    "st.global.u32 [%rd1], %r4;\n"
			    "BB0_2:\n"
			    "mov.u32 %index_x, 0;\n"
			    "BB0_1:\n"
			    "add.u32 %index_x, %index_x, 1;\n"
			    "setp.lt.u32 %p1, %index_x, 10;\n"
			    "@%p1 bra BB0_1;\n"
			    "st.global.u32 [%rd1+4], %index_x;\n"
			    "ret;\n" );
			expect_contains( named, "index_x" );
			EXPECT_FALSE( line_containing( named, "threadIdx.x" ).contains( "index_" ) )
			    << named;
		}

		TEST( ReadableIndices, KeepsFlatGeneratedNames )
		{
			const auto text = kernel_text( index_registers,
			    "ld.param.u64 %rd1, [out];\n"
			    "mov.u32 %r1, %ntid.x;\n"
			    "mov.u32 %r2, %ctaid.x;\n"
			    "mov.u32 %r3, %tid.x;\n"
			    "mad.lo.s32 %r4, %r1, %r2, %r3;\n"
			    "st.global.u32 [%rd1], %r4;\n"
			    "ret;\n",
			    false );
			EXPECT_EQ( count_of( text, "index_" ), 0u ) << text;
			expect_contains( text, "kd_r0{};" );
		}
	}
}
