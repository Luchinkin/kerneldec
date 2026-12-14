#include "families.hh"

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		const scalar word = make_scalar( 'u', 32 );

		void constant_load( std::vector<form>& result, std::string declarations,
		    std::string spelling, std::string address, std::uint64_t expected )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), word, "%d, [" + address + "]" ) );
			item.module_declarations = std::move( declarations );
			item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
			item.reference = lane_reference( [ expected ]( const form&, const input&,
			                                     std::size_t ) { return expected; } );
		}

		void constant_expressions( std::vector<form>& result )
		{
			const auto probe = [ & ]( std::string expression, std::uint64_t expected,
			                       const scalar& type = make_scalar( 'u', 64 ) )
			{
				auto& item = result.emplace_back( make_form(
				    "mov." + type.name, type, "%d, " + std::move( expression ) ) );
				item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
				item.reference = lane_reference(
				    [ expected ]( const form&, const input&, std::size_t )
				    { return expected; } );
			};
			// ISA 4.5.5 and sm_120: ptxas 13.5 uses the selected ternary
			// arm's type, unsigned remainder and the low six shift-count bits.
			probe( "(1 ? -1 : 0U) >> 63", UINT64_MAX );
			probe( "(0 ? 1U : -1) < 0", 1 );
			probe( "(-2 % -1) >> 63", 1 );
			probe( "-7 % 3", 0 );
			probe( "(-1 | 0) >> 63", UINT64_MAX );
			probe( "1 << 65", 2 );
			probe( "1 << -1", std::uint64_t{ 1 } << 63 );
			probe( "(.s64)0x8000000000000000 >> 63U", UINT64_MAX );
			probe( "((.u64)-1) / 2", INT64_MAX );
			probe( "-7 / 3", UINT64_MAX - 1 );
			probe( "(0U - 1) >> 63", 1 );
			probe( "0x7fffffffffffffff + 1", std::uint64_t{ 1 } << 63 );
			probe( "~0 >> 63", 1 );
			probe( "-1 < 0U", 0 );
			probe( "(0b11U * 07 + 1 << 1) ^ 0x10", 60 );
			probe( "!0 && 7 > 4 || 0 ? 33 : 44", 33 );
			constant_load( result,
			    ".global .align 4 .u8 modform_expr[010] = { 0, 0, 0, 0, "
			    "0xFF(WARP_SZ*2), 0xFF00(0B101 << 8), 0xFF0000(077 << 16), "
			    "1 ? 3 : 7 };\n",
			    "ld.global.u32", "modform_expr+(1<<2)", 0x033f0540 );

			// ISA 4.5.2: all arithmetic precedes the one rounding at the use.
			// Expected encodings are literal bits, not host floating-point operations.
			const auto f64 = make_scalar( 'f', 64 );
			const auto f32 = make_scalar( 'f', 32 );
			probe( "+2.0 + 3.0 * -(1.5 - .5) / 2.0", 0x3fe0000000000000, f64 );
			probe( "0.0 / -2.0", 0x8000000000000000, f64 );
			probe( "0d0000000000000003 / 2.0", 2, f64 );
			probe( "0d7fefffffffffffff * 2.0", 0x7ff0000000000000, f64 );
			probe( "9007199254740992.0 + 1.0 - 9007199254740992.0", 0, f64 );
			probe( "0d7ff0000000000000 * 0.0", 0xfff8000000000000, f64 );
			probe( "0d7ff0000000000001 + 1.0", 0x7ff8000000000001, f64 );
			probe( "0d7ff8000000001234 + 0dfff8000000005678", 0xfff8000000005678, f64 );
			probe( "0d7ff8000000001234 - 0dfff8000000005678", 0x7ff8000000001234, f64 );
			probe( "16777216.0 + 1.0 - 16777216.0", 0x3f800000, f32 );
			probe( "1.0 + 0d3e70000000000000", 0x3f800000, f32 );
			probe( "1.0 + 0d3e70000001000000", 0x3f800001, f32 );
			probe( "0d36a0000000000000 * 1.5", 2, f32 );
			// ptxas 13.5 accepts floating comparisons but only integer ?: arms.
			probe( "0.0 == -0.0 && 1.0 < 2.0 ? 010 : 0b11", 8 );
			probe( "0d7ff8000000000001 != 1.0 && !(0d7ff8000000000001 <= 1.0)", 1 );
			probe( "((1.0 > 2.0) - (1.0 >= 1.0)) >> 63", UINT64_MAX );
			constant_load( result, ".global .f32 modform_zero = -0.0 * 3.0;\n",
			    "ld.global.u32", "modform_zero", 0x80000000 );
		}

		// ISA 5.4.8: UUID globals are read-only and require .unified on the load
		// address. Linking requires a unified symbol index unavailable to the GPU harness.
		void unified_variables( std::vector<form>& result )
		{
			const auto probe = [ & ]( std::string declaration, std::string address )
			{
				auto& item = result.emplace_back( make_form(
				    "ld.global.u32", word, "%d, [" + address + "].unified" ) );
				item.module_declarations = std::move( declaration );
				item.target = 90;
				item.doc_derived = true;
			};
			probe( ".global .attribute(.unified(19,95)) .align 4 .u32 modform_scalar = "
			       "77;\n",
			    "modform_scalar" );
			probe( ".global .attribute(.unified(4294967297,8589934595)) .align 8 "
			       ".u32 modform_array[2] = { 0x11223344, 0xaabbccdd };\n",
			    "modform_array+4" );
		}

		void shaped_variables( std::vector<form>& result )
		{
			constant_load( result,
			    ".global .attribute(.managed) .u32 modform_managed = 0x92345678;\n",
			    "ld.global.u32", "modform_managed", 0x92345678 );
			constant_load( result,
			    ".visible .global .attribute(.managed) .align 8 .u32 "
			    "modform_visible[] = { 10, 19 };\n",
			    "ld.global.u32", "modform_visible+4", 19 );
			constant_load( result, "", "ld.global.u32", "modform_hidden", 33 );
			result.back().declarations
			    = "\t.global .attribute(.managed) .u32 modform_hidden = 33;\n";
			constexpr auto grid
			    = ".global .u32 modform_grid[3][2] = { { 1, 2 }, { 3, 4 } };\n";
			constant_load( result, grid, "ld.global.u32", "modform_grid+8", 3 );
			constant_load( result, grid, "ld.global.u32", "modform_grid+12", 4 );
			constant_load( result, grid, "ld.global.u32", "modform_grid+20", 0 );
			constant_load( result,
			    ".global .u32 modform_cube[][2][2] = { { { 1, 2 }, { 3, 4 } }, { { 5, "
			    "6 }, { 7, 8 } } };\n",
			    "ld.global.u32", "modform_cube+16", 5 );
			constant_load( result,
			    ".global .v4 .f32 modform_lanes = { 1.0, 2.0, 3.0, 4.0 };\n",
			    "ld.global.u32", "modform_lanes+8", 0x40400000 );
			constexpr auto pairs
			    = ".const .v2 .u32 modform_pairs[3] = { { 5, 6 }, { 7, 8 } };\n";
			constant_load( result, pairs, "ld.const.u32", "modform_pairs+12", 8 );
			constant_load( result, pairs, "ld.const.u32", "modform_pairs+16", 0 );
			constant_load( result, ".global .u32 modform_empty[2] = {};\n",
			    "ld.global.u32", "modform_empty+4", 0 );
			// Without a linked definition ptxas and NVCC both turn an external variable into
			// a zero-initialized definition (whole-program compilation); the linked_module
			// fixture binds external variables to another module.
			constant_load( result,
			    ".extern .global .align 4 .u32 modform_outside[2];\n", "ld.global.u32",
			    "modform_outside+4", 0 );
			constant_load( result, ".extern .const .u32 modform_outside_constant;\n",
			    "ld.const.u32", "modform_outside_constant", 0 );
		}

		// Report alternate halves on adjacent threads. A masked-off load leaves
		// both halves at the standard sentinel; no uninitialized storage is read.
		void wide_storage( std::vector<form>& result )
		{
			const auto probe = [ & ]( std::string opcode, std::string address,
			                       std::string declaration, std::string prepare )
			{
				auto& item = result.emplace_back( make_form( std::move( opcode ),
				    make_scalar( 'b', 64 ), "%wide, " + address ) );
				item.target = 70;
				item.declarations = "\t.reg .b128 %wide;\n" + declaration;
				item.boundaries = standard_boundaries( 64 );
				item.body = [ prepare = std::move( prepare ) ](
				                const form& self, std::ostream& out )
				{
					out << prepare << "\tmov.b128 %wide, {%d, %d};\n";
					write_dispatch( out, self.instruction );
					out << "done:\n\tmov.b128 {%a, %b}, %wide;\n"
					       "\tand.b32 %temp, %index, 1;\n"
					       "\tsetp.ne.u32 %condition, %temp, 0;\n"
					       "\tselp.b64 %value, %b, %a, %condition;\n"
					       "\tst.global.u64 [%out], %value;\n";
				};
				item.reference = lane_reference(
				    []( const form&, const input& values, std::size_t thread )
				    { return thread % 2 == 0 ? values.a : values.b; } );
			};
			// One 16-byte element per thread in the 8x2x2 CTA.
			probe( "ld.shared.b128", "modform_tile[%temp]",
			    "\t.shared .b128 modform_tile[32];\n",
			    "\tand.b32 %temp, %index, 31;\n\tmov.b128 %wide, {%a, %b};\n"
			    "\tst.shared.b128 modform_tile[%temp], %wide;\n" );
			probe( "ld.local.b128", "[modform_slot]", "\t.local .b128 modform_slot;\n",
			    "\tmov.b128 %wide, {%a, %b};\n"
			    "\tst.local.b128 [modform_slot], %wide;\n" );
			probe( "ld.param.b128", "[payload]", "", "" );
			result.back().parameter_type = "b128";
			result.back().reference
			    = lane_reference( []( const form&, const input&, std::size_t thread )
			        { return thread % 2 == 0 ? parameter_value : parameter_high; } );
		}

		// ptxas indexes vector arrays in scalar units, even for a single vector.
		void vector_parameters( std::vector<form>& result )
		{
			for ( const bool dynamic : { false, true } )
			{
				auto& item = result.emplace_back( make_form( "ld.param.u32", word,
				    dynamic ? "%d, payload[%temp]" : "%d, payload[1]" ) );
				item.parameter_type = "align 16 .v4 .u32";
				item.parameter_elements = 1;
				item.boundaries = standard_boundaries( 32 );
				if ( dynamic )
				{
					item.body = []( const form& self, std::ostream& out )
					{
						out << "\tand.b32 %temp, %a, 3;\n";
						write_standard_body( self, out );
					};
				}
				item.reference = lane_reference(
				    [ dynamic ]( const form&, const input& values, std::size_t )
				    {
					    const auto index = dynamic ? values.a & 3 : 1;
					    const auto pair
					        = index < 2 ? parameter_value : parameter_high;
					    return pair >> ( 32 * ( index % 2 ) );
				    } );
			}
		}

		constexpr auto data
		    = ".global .u32 modform_data[4] = { 0x11, 0x22, 0x33, 0x44 };\n";

		void pointer_load( std::vector<form>& result, std::string declarations,
		    std::string prepare, lane_function compute )
		{
			auto& item
			    = result.emplace_back( make_form( "ld.u32", word, "%d, [%generic]" ) );
			item.module_declarations = std::string( data ) + std::move( declarations );
			item.boundaries = standard_boundaries( 32 );
			item.body = [ prepare = std::move( prepare ) ](
			                const form& loaded, std::ostream& out )
			{
				out << prepare;
				write_standard_body( loaded, out );
			};
			item.reference = lane_reference( compute );
		}

		void address_initializers( std::vector<form>& result )
		{
			pointer_load( result,
			    ".global .u64 modform_pointers[2] = { generic(modform_data)+4, "
			    "generic(modform_data)+4+8 };\n",
			    "\tand.b64 %value, %raw_a, 1;\n\tshl.b64 %value, %value, 3;\n"
			    "\tmov.u64 %memory, modform_pointers;\n\tadd.u64 %memory, %memory, "
			    "%value;\n"
			    "\tld.global.u64 %generic, [%memory];\n",
			    []( const form&, const input& values, std::size_t )
			    { return std::uint64_t{ ( values.a & 1 ) != 0 ? 0x44u : 0x22u }; } );
			pointer_load( result,
			    ".const .u32 modform_constant[2] = { 0x55, 0x66 };\n"
			    ".global .u64 modform_constant_pointer = "
			    "generic(modform_constant)+4;\n",
			    "\tld.global.u64 %generic, [modform_constant_pointer];\n",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 0x66 }; } );
			pointer_load( result,
			    ".const .u64 modform_held = generic(modform_data)+8;\n",
			    "\tld.const.u64 %generic, [modform_held];\n",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 0x33 }; } );
			pointer_load( result,
			    ".global .attribute(.managed) .u64 modform_address = "
			    "generic(modform_data)+4;\n",
			    "\tld.global.u64 %generic, [modform_address];\n",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 0x22 }; } );
			pointer_load( result, ".const .u32 modform_fixed[2] = { 9, 77 };\n",
			    "\tld.global.u64 %generic, [modform_local_pointer];\n",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 77 }; } );
			result.back().declarations
			    = "\t.global .attribute(.managed) .u64 modform_local_pointer = "
			      "generic(modform_fixed)+4;\n";
			// NVCC spells a pointer at an unaligned offset of a packed struct as mask() bytes.
			std::string packed = ".global .u8 modform_packed[10] = { 7";
			std::string assemble = "\tmov.u64 %generic, 0;\n";
			for ( unsigned byte = 0; byte < 8; ++byte )
			{
				packed += ", 0xFF";
				packed += std::string( byte * 2, '0' );
				packed += "(generic(modform_data)+8)";
				assemble += "\tld.global.u8 %temp, [modform_packed+"
				    + std::to_string( byte + 1 )
				    + "];\n\tcvt.u64.u32 %value, %temp;\n\tshl.b64 %value, %value, "
				    + std::to_string( byte * 8 )
				    + ";\n\tor.b64 %generic, %generic, %value;\n";
			}
			pointer_load( result, packed + ", 9 };\n", assemble,
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 0x33 }; } );
		}

		void function_table( std::vector<form>& result )
		{
			auto& item = result.emplace_back(
			    make_form( "call", word, "(%d), %generic, (%b), modform_prototype" ) );
			item.module_declarations = ".func (.reg .b32 r) modform_increment(.reg "
			                           ".b32 x)\n{\n\tadd.u32 r, x, 1;\n"
			                           "\tret;\n}\n"
			                           ".func (.reg .b32 r) modform_double(.reg .b32 "
			                           "x)\n{\n\tshl.b32 r, x, 1;\n"
			                           "\tret;\n}\n"
			                           ".global .u64 modform_table[2] = { "
			                           "modform_increment, modform_double };\n";
			item.declarations = "\tmodform_prototype: .callprototype (.reg .b32 _) _ "
			                    "(.reg .b32 _);\n";
			item.boundaries = standard_boundaries( 32 );
			item.body = []( const form& called, std::ostream& out )
			{
				out << "\tand.b64 %value, %raw_a, 1;\n\tshl.b64 %value, %value, "
				       "3;\n"
				       "\tmov.u64 %memory, modform_table;\n\tadd.u64 %memory, "
				       "%memory, %value;\n"
				       "\tld.global.u64 %generic, [%memory];\n";
				write_standard_body( called, out );
			};
			item.reference = lane_reference(
			    []( const form&, const input& values, std::size_t )
			    {
				    const auto value = values.b & mask( 32 );
				    return ( values.a & 1 ) != 0 ? value << 1 : value + 1;
			    } );
		}

		// ISA 6.4.2: sign-extend an .s index and scale by element size modulo 2^32.
		void operand_forms( std::vector<form>& result )
		{
			const auto indexed = [ & ]( std::string spelling, std::string operands,
			                         std::string declarations, std::string prepare,
			                         lane_function compute )
			{
				auto& item = result.emplace_back( make_form(
				    std::move( spelling ), word, std::move( operands ) ) );
				item.module_declarations = data;
				item.declarations = std::move( declarations );
				item.boundaries = standard_boundaries( 32 );
				item.body = [ prepare = std::move( prepare ) ](
				                const form& self, std::ostream& out )
				{
					out << "\tcvt.u32.u64 %temp, %raw_a;\n\tand.b32 %temp, "
					       "%temp, 3;\n"
					    << prepare;
					write_standard_body( self, out );
				};
				item.reference = lane_reference( compute );
			};
			indexed( "ld.global.u32", "%d, modform_data[WARP_SZ/16]", "", "",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 0x33 }; } );
			indexed( "ld.global.u32", "%d, modform_data[2]", "", "",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 0x33 }; } );
			indexed( "ld.global.u32", "%d, modform_data[%temp]", "", "",
			    []( const form&, const input& values, std::size_t )
			    { return std::uint64_t{ 0x11 } * ( ( values.a & 3 ) + 1 ); } );
			indexed( "add.u32", "%d, %modform_v.x, %modform_v.w",
			    "\t.reg .v4 .u32 %modform_v;\n",
			    "\tld.global.u32 %modform_v.x, modform_data[0];\n"
			    "\tld.global.u32 %modform_v.a, [modform_data+12];\n"
			    "\tadd.u32 %modform_v.y, %modform_v.r, %temp;\n",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 0x55 }; } );
			constant_load( result,
			    ".global .u8 modform_masked[4] = { 0xFF(1000 + 546), 0xFF00(131187), "
			    "0xFF0000(0x12345678 - 0x10000), 7 };\n",
			    "ld.global.u32", "modform_masked", 0x0733000a );
			pointer_load( result, "", "\tld.global.u64 %generic, [modform_local];\n",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{ 0x44 }; } );
			result.back().declarations
			    = "\t.global .u64 modform_local = generic(modform_data)+12;\n";
			// A kernel's address is module-layout dependent (0 for the first entry on
			// sm_120), so only its equality with the initialized table entry is checked.
			auto& kernel
			    = result.emplace_back( make_form( "cvt.u32.u64", word, "%d, %value" ) );
			kernel.module_declarations
			    = ".visible .entry modform_kernel() { ret; }\n"
			      ".global .u64 modform_kernels[1] = { modform_kernel };\n";
			kernel.boundaries = { { 0, 0, 0, 0 } };
			kernel.body = []( const form& self, std::ostream& out )
			{
				out << "\tld.global.u64 %value, [modform_kernels];\n"
				       "\tmov.u64 %generic, modform_kernel;\n"
				       "\txor.b64 %value, %value, %generic;\n";
				write_standard_body( self, out );
			};
			kernel.reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return std::uint64_t{}; } );
		}

		// ISA 9.7.14.5: the array itself is the last operand, not a prototype
		// label. The address loaded from it still selects the callee per lane.
		void indirect_call_tables( std::vector<form>& result )
		{
			const auto add = [ & ]( std::string space, bool local, bool split )
			{
				auto& item = result.emplace_back( make_form( "call", word,
				    split ? "(modform_out), %generic, (modform_in), modform_table"
				          : "(%d), %generic, (%b), modform_table" ) );
				item.module_declarations
				    = ".func (.param .b32 r) modform_plus(.param .b32 x)\n{\n"
				      "\t.reg .b32 %v;\n\tld.param.b32 %v, [x];\n"
				      "\tadd.u32 %v, %v, 17;\n\tst.param.b32 [r], %v;\n\tret;\n}\n"
				      ".func (.param .b32 r) modform_flip(.param .b32 x)\n{\n"
				      "\t.reg .b32 %v;\n\tld.param.b32 %v, [x];\n"
				      "\txor.b32 %v, %v, 0x5a01c37e;\n"
				      "\tst.param.b32 [r], %v;\n\tret;\n}\n";
				( local ? item.declarations : item.module_declarations ) += space
				    + " .u64 modform_table[2] = { modform_flip, modform_plus };\n";
				if ( split )
				{
					item.declarations += "\t.reg .b16 %lo, %hi;\n";
				}
				item.body = [ space, split ]( const form& self, std::ostream& out )
				{
					out << "\tand.b64 %value, %raw_a, 1;\n"
					       "\tshl.b64 %value, %value, 3;\n"
					       "\tmov.u64 %memory, modform_table;\n"
					       "\tadd.u64 %memory, %memory, %value;\n\tld"
					    << space << ".u64 %generic, [%memory];\n";
					if ( !split )
					{
						write_standard_body( self, out );
						return;
					}

					// Call parameter accesses must be unconditional. Only copy the
					// returned bits into the sentinel register if the call ran.
					out << "\tmov.b32 {%lo, %hi}, %b;\n"
					       "\tsetp.eq.u32 %dispatch, %mode, 1;\n"
					       "\t@%dispatch bra positive;\n"
					       "\tsetp.eq.u32 %dispatch, %mode, 2;\n"
					       "\t@%dispatch bra negative;\n";
					const auto invoke = [ & ]( const char* guard )
					{
						out << "\t{\n\t.param .b32 modform_in, "
						       "modform_out;\n"
						       "\tst.weak.param::func.cs.b16 "
						       "[modform_in+2], %hi;\n"
						       "\tst.param.wb.b16 [modform_in], %lo;\n\t"
						    << guard << self.instruction
						    << "\n\tld.param::func.cg.u32 %temp, "
						       "[modform_out];\n\t"
						    << guard
						    << "mov.b32 %d, %temp;\n\t}\n\tbra done;\n";
					};
					invoke( "" );
					out << "positive:\n";
					invoke( "@%guard " );
					out << "negative:\n";
					invoke( "@!%guard " );
					write_result( out, self );
				};
				// Distinct bytes, a carry across the split and full-width wrap.
				for ( const auto value : { 0x80fe017du, 0x1234ffffu, 0xfffffff0u } )
				{
					for ( const auto choice : { 0u, 1u } )
					{
						item.boundaries.push_back(
						    { choice, value, 0, 0 } );
						item.boundaries.push_back(
						    { choice, value, 0, 1 } );
					}
				}
				item.reference = lane_reference(
				    []( const form&, const input& values, std::size_t )
				    {
					    return ( values.a & 1 ) ? values.b + 17
					                            : values.b ^ 0x5a01c37eu;
				    } );
			};
			for ( const auto space : { ".global", ".const" } )
			{
				add( space, false, false );
				add( space, true, false );
			}
			add( ".const", true, true );
		}

		// ISA 11.9.1: the launch counts clusters but the probe indexes the expanded
		// CTA grid. Check both the split axis and the nonconstant cluster coordinates.
		void cluster_grids( std::vector<form>& result )
		{
			for ( const unsigned split : { 0u, 2u } )
			{
				const auto add = [ & ]( std::string source, lane_function compute )
				{
					auto& item = result.emplace_back(
					    make_form( "mov.u32", word, "%d, " + source ) );
					item.target = 90;
					item.blocks_are_clusters = true;
					item.cluster = { 1, 1, 1 };
					item.cluster[ split ] = 2;
					item.entry_directives
					    = ".blocksareclusters\n.reqntid 8, 2, 2\n";
					item.entry_directives += split == 0
					    ? ".reqnctapercluster 2, 1, 1\n"
					    : ".explicitcluster\n.reqnctapercluster 1, 1, 2\n";
					item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
					item.reference = lane_reference( compute );
				};
				const std::string axis = split == 0 ? ".x" : ".z";
				add( "%nctaid" + axis,
				    []( const form&, const input&, std::size_t ) -> std::uint64_t
				    { return 2; } );
				add( "%nclusterid" + axis,
				    []( const form&, const input&, std::size_t ) -> std::uint64_t
				    { return 1; } );
				add( "%cluster_nctaid" + axis,
				    []( const form&, const input&, std::size_t ) -> std::uint64_t
				    { return 2; } );
				const auto position = []( const form& item, const input&,
				                          std::size_t thread ) -> std::uint64_t
				{ return item.cluster[ 0 ] == 2 ? thread / 32 % 2 : thread / 192; };
				add( "%ctaid" + axis, position );
				add( "%cluster_ctaid" + axis, position );
				add( "%clusterid.x",
				    []( const form& item, const input&,
				        std::size_t thread ) -> std::uint64_t
				    { return thread / 32 % 2 / item.cluster[ 0 ]; } );
				add( "%clusterid.y",
				    []( const form&, const input&,
				        std::size_t thread ) -> std::uint64_t
				    { return thread / 64 % 3; } );
				add( "%clusterid.z",
				    []( const form& item, const input&,
				        std::size_t thread ) -> std::uint64_t
				    { return thread / 192 / item.cluster[ 2 ]; } );
			}
		}

		// Symbols are module-wide: give each form's declarations its own names.
		void rename( form& item, std::size_t index )
		{
			const auto suffix = "modform" + std::to_string( index ) + "_";
			for ( auto* text :
			    { &item.module_declarations, &item.declarations, &item.instruction } )
			{
				for ( auto at = text->find( "modform_" ); at != std::string::npos;
				    at = text->find( "modform_", at + suffix.size() ) )
				{
					text->replace( at, 8, suffix );
				}
			}
			item.body = [ body = std::move( item.body ), suffix ](
			                const form& self, std::ostream& out )
			{
				std::ostringstream generated;
				body( self, generated );
				auto text = generated.str();
				for ( auto at = text.find( "modform_" ); at != std::string::npos;
				    at = text.find( "modform_", at + suffix.size() ) )
				{
					text.replace( at, 8, suffix );
				}
				out << text;
			};
		}
	}

	std::vector<form> declarations_forms()
	{
		std::vector<form> result;
		constant_expressions( result );
		shaped_variables( result );
		wide_storage( result );
		vector_parameters( result );
		address_initializers( result );
		function_table( result );
		operand_forms( result );
		unified_variables( result );
		indirect_call_tables( result );
		for ( std::size_t index = 0; index < result.size(); ++index )
		{
			rename( result[ index ], index );
		}
		cluster_grids( result );
		return result;
	}
}
