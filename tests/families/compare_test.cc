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
		// Register indices: %a r0, %b r1, %x r2, %y r3, %h r4, %p r5, %q r6, %c r7, %f r8, %fd r9.
		constexpr std::string_view registers
		    = ".reg .b32 %a, %b; .reg .b64 %x, %y; .reg .b16 %h; "
		      ".reg .pred %p, %q, %c; .reg .f32 %f; .reg .f64 "
		      "%fd;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset = text.find( offending, text.find( body ) );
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
			expect_span( parsed.error(), text, body, offending, message );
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
			expect_span( lifted.error(), text, body, offending, message );
		}

		void expect_lifts( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			const auto parsed
			    = ptx::parse_module( module_text( body, version, target ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
		}

		ptx::instruction_operation decode( std::string_view body )
		{
			auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			return std::move( parsed->entries.front().instructions.front().operation );
		}

		ir::kernel lift_kernel( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit_module( std::string_view text, cuda::emit_options options )
		{
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, options );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		std::string emit( std::string_view body, cuda::emit_options options = {} )
		{
			return emit_module( module_text( body ), options );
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

		ir::expression_id assigned( const ir::kernel& kernel )
		{
			return std::get<ir::assign>( kernel.statements.back().operation ).value;
		}

		TEST( CompareDecode, ReadsCombinationsComplementsAndSinks )
		{
			const auto combined = std::get<ptx::compare>(
			    decode( "setp.ltu.and.ftz.f32 %p|%q, %a, 1.5, !%c;" ) );
			EXPECT_EQ( combined.relation, ptx::comparison::ltu );
			EXPECT_TRUE( combined.flush_subnormals );
			EXPECT_EQ( combined.type,
			    ( ptx::scalar_type{ ptx::type_class::floating_point, 32 } ) );
			EXPECT_EQ( combined.destination.id, ptx::register_id{ 5 } );
			ASSERT_TRUE( combined.complement );
			EXPECT_EQ( combined.complement->id, ptx::register_id{ 6 } );
			ASSERT_TRUE( combined.combination );
			EXPECT_EQ(
			    combined.combination->operation, ptx::boolean_operation::conjunction );
			EXPECT_TRUE( combined.combination->negated );
			EXPECT_EQ(
			    std::get<ptx::register_id>( combined.combination->predicate.value ),
			    ptx::register_id{ 7 } );
			EXPECT_EQ( std::get<ptx::immediate>( combined.right.value ).kind,
			    ptx::literal_kind::double_precision );

			const auto sunk = std::get<ptx::compare>(
			    decode( "setp.num.xor.f64 _|%q, %x, %y, 1;" ) );
			EXPECT_TRUE( sunk.destination.sink() );
			ASSERT_TRUE( sunk.complement );
			EXPECT_FALSE( sunk.complement->sink() );
			ASSERT_TRUE( sunk.combination );
			EXPECT_FALSE( sunk.combination->negated );
			EXPECT_EQ(
			    std::get<ptx::immediate>( sunk.combination->predicate.value ).value,
			    1u );

			const auto set = std::get<ptx::compare_set>(
			    decode( "set.nan.or.s32.f64 %a, %x, %y, %c;" ) );
			EXPECT_EQ( set.relation, ptx::comparison::nan );
			EXPECT_EQ( set.result_type,
			    ( ptx::scalar_type{ ptx::type_class::signed_integer, 32 } ) );
			EXPECT_EQ(
			    set.combination->operation, ptx::boolean_operation::disjunction );

			const auto sign = std::get<ptx::sign_select>(
			    decode( "slct.ftz.b16.f32 %h, %h, 1, %f;" ) );
			EXPECT_TRUE( sign.floating_condition );
			EXPECT_TRUE( sign.flush_subnormals );
			EXPECT_EQ( sign.type, ( ptx::scalar_type{ ptx::type_class::bit, 16 } ) );
		}

		TEST( CompareDecode, RejectsUnsupportedSpellingsAtTheirSpans )
		{
			expect_parse_error(
			    "setp.lt.f32 _, %a, %b;", "_", "sink symbol '_' is not allowed here" );
			expect_parse_error( "setp.lt.and.sat.f32 %p, %a, %b, %c;", ".sat",
			    "unsupported modifier '.sat'" );
			expect_parse_error(
			    "set.lt.u64.f32 %x, %a, %b;", ".u64", "unsupported modifier '.u64'" );
			expect_parse_error(
			    "set.lt", "set.lt", "expected destination type in 'set.lt'" );
			expect_parse_error(
			    "slct.s32.u32 %a, %b, %a, %b;", ".u32", "unsupported modifier '.u32'" );
			expect_parse_error( "slct.ftz.u32.s32 %a, %b, %a, %b;", ".ftz",
			    "unsupported modifier '.ftz'" );
			expect_parse_error(
			    "slct.u32", "slct.u32", "expected condition type in 'slct.u32'" );

			const auto text = module_text( "setp.lt.f32 _|_, %a, %b;" );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed );
			EXPECT_EQ( parsed.error().message, "sink symbol '_' is not allowed here" );
			EXPECT_EQ( parsed.error().span.offset, text.find( "_|_" ) + 2 );
		}

		TEST( CompareLift, EnforcesTypesOperandsAndTargets )
		{
			expect_lift_error( "setp.lo.f32 %p, %a, %b;", "setp.lo.f32",
			    "'setp.lo.f32' does not support type .f32" );
			expect_lift_error( "setp.equ.u32 %p, %a, %b;", "setp.equ.u32",
			    "'setp.equ.u32' does not support type .u32" );
			expect_lift_error( "setp.lt.ftz.f64 %p, %x, %y;", "setp.lt.ftz.f64",
			    "'setp.lt.ftz.f64' does not support type .f64" );
			expect_lift_error( "setp.eq.ftz.b32 %p, %a, %b;", "setp.eq.ftz.b32",
			    "'setp.eq.ftz.b32' does not support type .b32" );
			expect_lift_error( "setp.lt.ftz.bf16 %p, %h, %h;", "setp.lt.ftz.bf16",
			    "'setp.lt.ftz.bf16' does not support type .bf16" );
			expect_lift_error( "set.lt.u16.f32 %h, %a, %b;", "set.lt.u16.f32",
			    "'set.lt.u16.f32' does not support type .f32" );
			expect_lift_error( "set.lt.and.f32.b32 %a, %a, %b, %c;",
			    "set.lt.and.f32.b32", "'set.lt.f32.b32' does not support type .b32" );
			expect_lift_error( "selp.f16 %h, %h, %h, %p;", "selp.f16",
			    "'selp.f16' does not support type .f16" );
			expect_lift_error( "slct.f16.s32 %h, %h, %h, %a;", "slct.f16.s32",
			    "'slct.f16' does not support type .f16" );
			expect_lift_error( "setp.lt.f32 %p, %a, 1;", "1",
			    "integer literals cannot be used as floating-point operands" );
			expect_lift_error(
			    "setp.lt.f32 %x|%p, %a, %b;", "%x", "expected a .pred register" );
			expect_lift_error(
			    "setp.lt.f32 %p|%x, %a, %b;", "%x", "expected a .pred register" );
			expect_lift_error(
			    "setp.lt.and.f32 %p, %a, %b, %x;", "%x", "expected a .pred register" );
			expect_lift_error( "setp.lt.and.f32 %p, %a, %b, 1.0;", "1.0",
			    "floating-point literals require a floating-point or bit-size "
			    "instruction "
			    "type" );
			expect_lift_error( "setp.lt.f64 %p, %fd, %a;", "%a",
			    "expected a 64-bit floating-point or bit-size register" );
			expect_lift_error( "set.lt.f32.f32 %x, %a, %b;", "%x",
			    "expected a 32-bit floating-point or bit-size register" );
			expect_lift_error( "set.lt.u32.f32 %f, %a, %b;", "%f",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error( "slct.u32.f32 %a, %b, %a, %x;", "%x",
			    "expected a 32-bit floating-point or bit-size register" );
			expect_lift_error( "slct.u32.f32 %a, %b, %a, 1;", "1",
			    "integer literals cannot be used as floating-point operands" );
			expect_lift_error( "selp.f32 %a, 1, %b, %p;", "1",
			    "integer literals cannot be used as floating-point operands" );
			expect_lift_error( "setp.lt.f32 %p, %a, %b;", "setp.lt.f32",
			    "'setp.lt.f32' requires sm_20 or newer", "9.5", "sm_13" );
			expect_lift_error( "set.lt.u32.f64 %a, %x, %y;", "set.lt.u32.f64",
			    "'set.lt.u32.f64' requires sm_13 or newer", "9.5", "sm_12" );
			expect_lift_error( "slct.u32.f32 %a, %b, %a, %f;", "slct.u32.f32",
			    "'slct.u32' requires sm_20 or newer", "9.5", "sm_13" );
			expect_lift_error( "selp.f64 %x, %x, %y, %p;", "selp.f64",
			    "'selp.f64' requires sm_13 or newer", "9.5", "sm_12" );
			expect_lifts( "setp.lt.ftz.f32 %p, %a, %b;", "9.5", "sm_13" );
			expect_lifts( "slct.ftz.u32.f32 %a, %b, %a, %f;", "9.5", "sm_13" );
			expect_lift_error( "setp.lt.f64 %p, %x, 0f3F800000;", "0f3F800000",
			    "single-precision hexadecimal literal is ambiguous in a .f64 context" );
			expect_lift_error( "selp.f64 %x, 0f3F800000, %y, %p;", "0f3F800000",
			    "single-precision hexadecimal literal is ambiguous in a .f64 context" );
			expect_lift_error( "slct.f64.f32 %x, %x, 0f00000001, %f;", "0f00000001",
			    "single-precision hexadecimal literal is ambiguous in a .f64 context" );
			expect_lifts( "setp.ne.b32 %p, %a, 0f3F800000;" );
		}

		TEST( CompareLift, LowersCombinationsAndComplementsBeforeWrites )
		{
			const auto pair = lift_kernel( "setp.ltu.and.ftz.f32 %p|%q, %a, %b, !%c;" );
			const auto& written
			    = std::get<ir::assign_pair>( pair.statements.back().operation );
			EXPECT_EQ( written.first, ir::variable_id{ 5 } );
			EXPECT_EQ( written.second, ir::variable_id{ 6 } );
			const auto& first = node<ir::bitwise_and>( pair, written.first_value );
			const auto& relation = node<ir::float_compare>( pair, first.left );
			EXPECT_EQ( relation.relation, ir::float_comparison::ltu );
			EXPECT_TRUE( relation.flush_subnormals );
			const auto& predicate = node<ir::bitwise_not>( pair, first.right );
			EXPECT_EQ( node<ir::variable_read>( pair, predicate.value ).variable,
			    ir::variable_id{ 7 } );
			const auto& second = node<ir::bitwise_and>( pair, written.second_value );
			EXPECT_EQ( node<ir::bitwise_not>( pair, second.left ).value, first.left );
			EXPECT_EQ( second.right, first.right );

			const auto complement = lift_kernel( "setp.eq.f64 _|%q, %x, %y;" );
			const auto& only
			    = std::get<ir::assign>( complement.statements.back().operation );
			EXPECT_EQ( only.destination, ir::variable_id{ 6 } );
			const auto& negation = node<ir::bitwise_not>( complement, only.value );
			EXPECT_EQ( node<ir::float_compare>( complement, negation.value ).relation,
			    ir::float_comparison::eq );

			const auto same = lift_kernel( "setp.lt.f32 %p|%p, %a, %b;" );
			const auto& kept = std::get<ir::assign>( same.statements.back().operation );
			EXPECT_EQ( kept.destination, ir::variable_id{ 5 } );
			EXPECT_EQ( node<ir::float_compare>( same, kept.value ).relation,
			    ir::float_comparison::lt );

			const auto literal = lift_kernel( "setp.ge.or.s32 %p, %a, %b, 1;" );
			const auto& either = node<ir::bitwise_or>( literal, assigned( literal ) );
			EXPECT_EQ( node<ir::compare>( literal, either.left ).relation,
			    ir::comparison::sge );
			EXPECT_EQ( node<ir::constant>( literal, either.right ).value, 1u );
		}

		TEST( CompareLift, LowersSetAndSignSelection )
		{
			const auto single = lift_kernel( "set.gt.f32.f64 %a, %x, %y;" );
			const auto& chosen = node<ir::select>( single, assigned( single ) );
			EXPECT_EQ( node<ir::float_compare>( single, chosen.condition ).relation,
			    ir::float_comparison::gt );
			EXPECT_EQ(
			    node<ir::constant>( single, chosen.when_true ).value, 0x3f800000u );
			EXPECT_EQ( node<ir::constant>( single, chosen.when_false ).value, 0u );

			const auto mask = lift_kernel( "set.hi.u32.u16 %a, %h, 7;" );
			const auto& masked = node<ir::select>( mask, assigned( mask ) );
			EXPECT_EQ( node<ir::compare>( mask, masked.condition ).relation,
			    ir::comparison::ugt );
			EXPECT_EQ(
			    node<ir::constant>( mask, masked.when_true ).value, 0xffffffffu );

			const auto floating = lift_kernel( "slct.ftz.f64.f32 %x, %x, %y, %f;" );
			const auto& selected = node<ir::select>( floating, assigned( floating ) );
			EXPECT_EQ( floating.expressions.at( assigned( floating ).index ).type,
			    ir::width::b64 );
			const auto& sign = node<ir::float_compare>( floating, selected.condition );
			EXPECT_EQ( sign.relation, ir::float_comparison::ge );
			EXPECT_TRUE( sign.flush_subnormals );
			EXPECT_EQ( node<ir::constant>( floating, sign.right ).value, 0u );

			const auto integer = lift_kernel( "slct.s16.s32 %h, %h, -2, %a;" );
			const auto& chosen_integer
			    = node<ir::select>( integer, assigned( integer ) );
			EXPECT_EQ( node<ir::compare>( integer, chosen_integer.condition ).relation,
			    ir::comparison::sge );
			EXPECT_EQ( node<ir::constant>( integer, chosen_integer.when_false ).value,
			    0xfffeu );
		}

		TEST( CompareRender, SpellsSignedRelationsAndLiteralBoundaries )
		{
			expect_contains( emit( "setp.lt.s32 %p, %a, %b;" ),
			    "kd_r5 = static_cast<std::int32_t>(kd_r0) < "
			    "static_cast<std::int32_t>(kd_r1);" );
			expect_contains( emit( "setp.le.s32 %p, -5, %b;" ),
			    "kd_r5 = -5 <= static_cast<std::int32_t>(kd_r1);" );
			expect_contains( emit( "setp.gt.s32 %p, 0x80000000, 0x7fffffff;" ),
			    "kd_r5 = (-2147483647 - 1) > 2147483647;" );
			expect_contains( emit( "setp.ge.s32 %p, %a, 1;" ),
			    "kd_r5 = static_cast<std::int32_t>(kd_r0) >= 1;" );
			expect_contains( emit( "setp.lt.s16 %p, %h, 0xfffb;" ),
			    "kd_r5 = static_cast<std::int16_t>(kd_r4) < -5;" );
			expect_contains( emit( "setp.le.s64 %p, 0x8000000000000000, %x;" ),
			    "kd_r5 = (-9223372036854775807ll - 1ll) <= "
			    "static_cast<std::int64_t>(kd_r2);" );
			expect_contains( emit( "setp.ge.s64 %p, -5, 0;" ), "kd_r5 = -5ll >= 0ll;" );
		}

		TEST( CompareRender, InterpretsByteOperandsAtTheirIRWidth )
		{
			// PTX setp has no .s8 form.
			ir::module input;
			auto& entry = input.kernels.emplace_back();
			entry.name = "kernel";
			entry.variables = { ir::width::b1, ir::width::b8 };
			entry.expressions = {
			    { ir::width::b8, ir::variable_read{ { 1 } } },
			    { ir::width::b8, ir::constant{ 0xfb } },
			    { ir::width::b1, ir::compare{ ir::comparison::sgt, { 0 }, { 1 } } },
			};
			entry.statements.push_back( { {}, ir::assign{ { 0 }, { 2 } } } );
			const auto output = cuda::emit_cuda( input );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output, "kd_r0 = static_cast<std::int8_t>(kd_r1) > -5;" );
		}

		TEST( CompareRender, SpellsExactFloatingRelations )
		{
			expect_contains( emit( "setp.ltu.f32 %p, %a, %b;" ),
			    "kd_r5 = !(__uint_as_float(kd_r0) >= __uint_as_float(kd_r1));" );
			expect_contains( emit( "setp.ne.f32 %p, %f, %b;" ),
			    "kd_r5 = __uint_as_float(kd_r8) < __uint_as_float(kd_r1) || "
			    "__uint_as_float(kd_r8) > __uint_as_float(kd_r1);" );
			expect_contains( emit( "setp.equ.f32 %p, %a, %b;" ),
			    "kd_r5 = !(__uint_as_float(kd_r0) < __uint_as_float(kd_r1) || "
			    "__uint_as_float(kd_r0) > __uint_as_float(kd_r1));" );
			expect_contains( emit( "setp.neu.f32 %p, %a, %b;" ),
			    "kd_r5 = __uint_as_float(kd_r0) != __uint_as_float(kd_r1);" );

			const auto flushed = emit( "setp.num.ftz.f32 %p, %a, %b;" );
			expect_contains( flushed,
			    "kd_r5 = kd_flush_f32(kd_r0) == kd_flush_f32(kd_r0) && "
			    "kd_flush_f32(kd_r1) == "
			    "kd_flush_f32(kd_r1);" );
			expect_contains( flushed,
			    "static __device__ inline float kd_flush_f32(std::uint32_t x)\n{\n    "
			    "return "
			    "__uint_as_float((x & 0x7f800000u) == 0u ? x & 0x80000000u : "
			    "x);\n}\n" );

			const auto wide = emit( "setp.nan.f64 %p, %x, 0d7FF8000000000000;" );
			expect_contains( wide,
			    "kd_r5 = kd_f64_bits(kd_r2) != kd_f64_bits(kd_r2) || "
			    "kd_f64_bits(std::uint64_t{9221120237041090560ull}) != "
			    "kd_f64_bits(std::uint64_t{9221120237041090560ull});" );
			expect_contains( wide,
			    "static __device__ inline double kd_f64_bits(std::uint64_t x)\n{\n    "
			    "double "
			    "value;\n    memcpy(&value, &x, sizeof(value));\n    return "
			    "value;\n}\n" );
		}

		TEST( CompareRender, ComplementsFloatingGuardsIncludingUnorderedInputs )
		{
			const auto inverted = []( std::string_view relation )
			{
				return emit( "setp." + std::string( relation )
				        + ".f32 %p, 0.0, 1.0;\n@!%p trap;\nret;",
				    { .readable = true } );
			};
			expect_contains( inverted( "ltu" ), "if (0.0f >= 1.0f)" );
			expect_contains( inverted( "lt" ), "if (!(0.0f < 1.0f))" );
			expect_contains( inverted( "eq" ), "if (0.0f != 1.0f)" );
			expect_contains( inverted( "neu" ), "if (0.0f == 1.0f)" );
			expect_contains( inverted( "equ" ), "if (0.0f < 1.0f || 0.0f > 1.0f)" );
			expect_contains( inverted( "ne" ), "if (!(0.0f < 1.0f || 0.0f > 1.0f))" );
			expect_contains( inverted( "nan" ), "if (0.0f == 0.0f && 1.0f == 1.0f)" );
			expect_contains( inverted( "num" ), "if (0.0f != 0.0f || 1.0f != 1.0f)" );
			expect_contains( inverted( "geu.ftz" ),
			    "if (kd_flush_f32(std::uint32_t{0u}) < "
			    "kd_flush_f32(std::uint32_t{1065353216u}))" );
		}

		TEST( CompareRender, KeepsPredicateCombinationsEagerAndGrouped )
		{
			const auto output
			    = emit( "ld.param.u32 %a, [n];\nsetp.eq.u32 %p, %a, 1;\n"
			            "setp.lt.or.f32 %q, 0.0, 1.0, %p;\n"
			            "setp.ge.and.f32 %c, 1.0, 0.0, %q;\n@!%c trap;\nret;",
			        { .readable = true } );
			expect_contains(
			    output, "if (!((1.0f >= 0.0f) & ((0.0f < 1.0f) | (kd_p0 == 1u))))" );

			const auto choice = emit( "setp.ltu.f32 %p, 0.0, 1.0;\n"
			                          "set.eq.xor.u32.f32 %a, 1.0, 0.0, !%p;\nret;",
			    { .readable = true } );
			expect_contains( choice, "((1.0f == 0.0f) ^ (0.0f >= 1.0f) ? " );
		}

		TEST( CompareRender, CancelsExplicitPredicateNotInNegatedGuard )
		{
			const auto output = emit( "setp.gtu.f32 %p, 1.0, 0.0;\n"
			                          "not.pred %q, %p;\n@!%q trap;\nret;",
			    { .readable = true } );
			expect_contains( output, "if (!(1.0f <= 0.0f))" );
		}

		TEST( CompareRender, UsesTheDeclaredWidthOfFoldedParameterLoads )
		{
			const auto output = emit_module(
			    ".version 9.5\n.target sm_80\n.address_size 64\n"
			    ".visible .entry kernel(.param .align 4 .b8 words[8]) {\n"
			    ".reg .b32 %a; .reg .pred %p;\nld.param.u32 %a, [words+4];\n"
			    "setp.eq.u32 %p, %a, 3;\n@%p trap;\nret;\n}",
			    { .readable = true } );
			expect_contains( output, "if (kd_param32(&kd_p0, 4u) == 3u)" );
		}

		TEST( CompareRender, EvaluatesBothDestinationsBeforeWriting )
		{
			expect_contains( emit( "setp.lt.xor.f32 %p|%q, %a, %b, %q;" ),
			    "{ const bool kd_first = static_cast<bool>((__uint_as_float(kd_r0) < "
			    "__uint_as_float(kd_r1)) ^ kd_r6); const bool kd_second = "
			    "static_cast<bool>((!(__uint_as_float(kd_r0) < "
			    "__uint_as_float(kd_r1))) ^ kd_r6); "
			    "kd_r5 = kd_first; kd_r6 = kd_second; };" );
			expect_contains( emit( "set.lt.f32.f32 %a, %a, %b;" ),
			    "kd_r0 = ((__uint_as_float(kd_r0) < __uint_as_float(kd_r1)) ? "
			    "std::uint32_t{1065353216u} : std::uint32_t{0u});" );
			expect_contains( emit( "slct.u32.f32 %a, %b, %a, %f;" ),
			    "kd_r0 = ((__uint_as_float(kd_r8) >= "
			    "__uint_as_float(std::uint32_t{0u})) ? "
			    "kd_r1 : kd_r0);" );
		}
	}
}
