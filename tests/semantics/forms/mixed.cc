// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107f or sm_100a/sm_103a).
#include "families.hh"

#include <array>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// PTX ISA 9.7.5. Scalar forms share the binary32 oracle in float_arithmetic.cc.
		void append_pairs( std::vector<form>& result )
		{
			const auto append = [ & ]( std::string spelling, unsigned destination_bits,
			                        std::string_view operands )
			{
				auto& item = result.emplace_back( make_form( std::move( spelling ),
				    make_scalar( 'b', 32 ), operands, destination_bits ) );
				item.target = 107;
				item.target_variant = 'f';
				item.doc_derived = true;
			};
			for ( const auto narrow : { ".f16x2", ".bf16x2" } )
			{
				for ( const std::string_view mode :
				    { "", ".rn", ".rz", ".rm", ".rp" } )
				{
					const auto suffix
					    = std::string( mode ) + ".f32x2" + narrow + ".f32x2";
					append( "add" + suffix, 64, "%d, %a, %c" );
					append( "sub" + suffix, 64, "%d, %a, %c" );
					if ( !mode.empty() )
					{
						// The syntax assigns .f32x2 to B as well as C and D.
						append( "fma" + suffix + ".f32x2", 64,
						    "%d, %a, %raw_b, %c" );
					}
				}
			}
			for ( const auto spelling :
			    { "add.rz.ftz.f16x2.f32x2.f32x2", "sub.rz.ftz.f16x2.f32x2.f32x2",
			        "mul.ftz.rz.f16x2.f32x2.f32x2", "add.rz.bf16x2.f32x2.f32x2",
			        "sub.rz.bf16x2.f32x2.f32x2", "mul.rz.bf16x2.f32x2.f32x2" } )
			{
				append( spelling, 32, "%d, %raw_a, %raw_c" );
			}
			append( "mul.f16x2.f16x2.bf16x2", 32, "%d, %a, %c" );
			append( "mul.bf16x2.bf16x2.f16x2", 32, "%d, %a, %c" );
		}

		// PTX ISA 9.7.6. Only unpadded FP4 occupies a half word. The independently
		// typed second multiplicand is C for mul but B for fma.
		void append_alternate( std::vector<form>& result, std::string_view op,
		    std::string_view suffix, std::string_view a, std::string_view second = {} )
		{
			std::string spelling;
			spelling.reserve( op.size() + suffix.size() + a.size() + second.size() );
			spelling.append( op ).append( suffix ).append( a ).append( second );
			const bool narrow_a = a == ".e2m1x4";
			const bool narrow_second = second == ".e2m1x4";
			const bool fused = op == "fma";
			std::string operands = narrow_a ? "%d, %a16" : "%d, %a";
			if ( fused )
			{
				operands += narrow_second ? ", %b16, %c" : ", %b, %c";
			}
			else
			{
				operands += narrow_second ? ", %c16" : ", %c";
			}
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), make_scalar( 'b', 32 ), operands ) );
			item.target = 100;
			item.target_variant = 'a';
			item.doc_derived = true;
			if ( narrow_a )
			{
				item.declarations += "\t.reg .b16 %a16;\n";
			}
			if ( narrow_second )
			{
				item.declarations
				    += fused ? "\t.reg .b16 %b16;\n" : "\t.reg .b16 %c16;\n";
			}
			item.body = [ narrow_a, narrow_second, fused ](
			                const form& probe, std::ostream& out )
			{
				if ( narrow_a )
				{
					out << "\tcvt.u16.u32 %a16, %a;\n";
				}
				if ( narrow_second )
				{
					out << ( fused ? "\tcvt.u16.u32 %b16, %b;\n"
					               : "\tcvt.u16.u32 %c16, %c;\n" );
				}
				write_standard_body( probe, out );
			};
		}
	}

	std::vector<form> mixed_forms()
	{
		std::vector<form> result;
		append_pairs( result );
		constexpr std::array<std::string_view, 7> formats{ ".e5m2x4", ".e4m3x4", ".e3m2x4",
		    ".e2m3x4", ".e2m1x4", ".e2m1p4x4", ".ue8m0x4" };
		for ( const auto modifier : { "", ".rn", ".satfinite", ".rn.satfinite" } )
		{
			for ( const auto destination : { ".e5m2x4", ".e4m3x4" } )
			{
				const auto suffix = std::string( modifier ) + destination;
				for ( const auto a : formats )
				{
					append_alternate( result, "add", suffix, a );
					append_alternate( result, "sub", suffix, a );
					for ( const auto second : formats )
					{
						append_alternate(
						    result, "mul", suffix, a, second );
						append_alternate(
						    result, "fma", suffix, a, second );
					}
				}
			}
		}
		return result;
	}
}
