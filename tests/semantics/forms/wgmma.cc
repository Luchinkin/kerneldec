// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90a).
#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		struct variant
		{
			std::string spelling;
			unsigned accumulators{};
			std::vector<std::string_view> accumulator_types;
			std::vector<std::string_view> a_types;
			bool sparse{};
			bool scaled{};
			bool transposable{};
			bool pair_selector{};
		};

		std::vector<unsigned> floating_widths()
		{
			std::vector<unsigned> result;
			for ( unsigned n = 8; n <= 256; n += 8 )
			{
				result.push_back( n );
			}
			return result;
		}

		std::vector<unsigned> integer_widths()
		{
			std::vector<unsigned> result{ 8, 16, 24 };
			for ( unsigned n = 32; n <= 256; n += 16 )
			{
				result.push_back( n );
			}
			return result;
		}

		std::string shape( bool sparse, unsigned n, unsigned k )
		{
			return std::string( sparse ? "wgmma.mma_async.sp" : "wgmma.mma_async" )
			    + ".sync.aligned.m64n" + std::to_string( n ) + "k"
			    + std::to_string( k );
		}

		std::vector<variant> variants()
		{
			const std::vector<std::string_view> half{ ".f16x2", ".b32" };
			const std::vector<std::string_view> single{ ".f32", ".b32" };
			const std::vector<std::string_view> integer{ ".s32", ".u32", ".b32" };
			const std::vector<std::string_view> bits{ ".b32" };
			std::vector<variant> result;
			for ( const bool sparse : { false, true } )
			{
				const unsigned scale = sparse ? 2 : 1;
				for ( const auto n : floating_widths() )
				{
					for ( const std::string_view d : { "f16", "f32" } )
					{
						const bool f16 = d == "f16";
						result.push_back( { shape( sparse, n, 16 * scale )
						        + "." + std::string( d ) + ".f16.f16",
						    f16 ? n / 4 : n / 2, f16 ? half : single, half,
						    sparse, true, true, sparse } );
					}
					result.push_back(
					    { shape( sparse, n, 16 * scale ) + ".f32.bf16.bf16",
					        n / 2, single, half, sparse, true, true, sparse } );
					result.push_back( { shape( sparse, n, 8 * scale )
					        + ".f32.tf32.tf32",
					    n / 2, single, bits, sparse, true, false, sparse } );
					for ( const std::string_view d : { "f16", "f32" } )
					{
						for ( const std::string_view a :
						    { "e4m3", "e5m2" } )
						{
							for ( const std::string_view b :
							    { "e4m3", "e5m2" } )
							{
								const bool f16 = d == "f16";
								result.push_back( { shape( sparse,
								                        n,
								                        32 * scale )
								        + "." + std::string( d )
								        + "." + std::string( a )
								        + "." + std::string( b ),
								    f16 ? n / 4 : n / 2,
								    f16 ? half : single, bits,
								    sparse, true, false, false } );
							}
						}
					}
				}
				for ( const auto n : integer_widths() )
				{
					for ( const std::string_view a : { "s8", "u8" } )
					{
						for ( const std::string_view b : { "s8", "u8" } )
						{
							const auto types = ".s32."
							    + std::string( a ) + "."
							    + std::string( b );
							const auto base
							    = shape( sparse, n, sparse ? 64 : 32 );
							for ( const auto& spelling : { base + types,
							          base + ".satfinite" + types,
							          base + types + ".satfinite" } )
							{
								result.push_back( { spelling, n / 2,
								    integer, integer, sparse, false,
								    false, false } );
							}
						}
					}
				}
			}
			for ( const auto n : integer_widths() )
			{
				result.push_back( { shape( false, n, 256 ) + ".s32.b1.b1.and.popc",
				    n / 2, integer, bits, false, false, false, false } );
			}
			return result;
		}

		std::string register_list( std::string_view prefix, unsigned count )
		{
			std::string result = "{";
			for ( unsigned index = 0; index < count; ++index )
			{
				result += index == 0 ? "" : ", ";
				result += "%" + std::string( prefix ) + std::to_string( index );
			}
			return result + "}";
		}

		std::string_view cycle(
		    const std::vector<std::string_view>& values, std::size_t index )
		{
			return values[ index % values.size() ];
		}

		form compile_only( std::string spelling, std::string instruction )
		{
			form item;
			item.spelling = std::move( spelling );
			item.instruction = std::move( instruction );
			item.type = make_scalar( 'u', 32 );
			item.destination_bits = 32;
			item.target = 90;
			item.target_variant = 'a';
			item.doc_derived = true;
			return item;
		}

		form synchronization( std::string spelling, std::string_view operands = {} )
		{
			auto text = spelling + std::string( operands ) + ";";
			auto item = compile_only( std::move( spelling ), std::move( text ) );
			item.body = write_standard_body;
			return item;
		}

		form multiply( const variant& value, std::size_t index )
		{
			const bool a_registers = index % 2 == 1;
			const auto guard = index % 3;
			std::string operands = register_list( "wd", value.accumulators ) + ", ";
			operands
			    += a_registers ? register_list( "wa", 4 ) : std::string( "%wdesc_a" );
			operands += ", %wdesc_b";
			if ( value.sparse )
			{
				operands += ", %wmeta, ";
				operands += value.pair_selector && index % 4 >= 2 ? "1" : "0";
			}
			constexpr std::array scales{ "%condition", "1", "0" };
			operands += ", ";
			operands += scales[ ( index / 2 ) % scales.size() ];
			if ( value.scaled )
			{
				operands += index % 4 == 0
				    ? ", -1, 1"
				    : ( index % 4 == 1 ? ", 1, -1" : ", 1, 1" );
			}
			if ( value.transposable )
			{
				if ( !a_registers )
				{
					operands += index % 4 < 2 ? ", 1" : ", 0";
				}
				operands += index % 3 == 0 ? ", 0" : ", 1";
			}
			const auto mma
			    = std::string(
			          guard == 0 ? "" : ( guard == 1 ? "@%guard " : "@!%guard " ) )
			    + value.spelling + " " + operands + ";";
			const auto wait
			    = "wgmma.wait_group.sync.aligned " + std::to_string( index % 2 ) + ";";
			auto item = compile_only( value.spelling,
			    "wgmma.fence.sync.aligned;\n" + mma
			        + "\nwgmma.commit_group.sync.aligned;\n" + wait );
			item.declarations = "\t.reg "
			    + std::string( cycle( value.accumulator_types, index ) ) + " %wd<"
			    + std::to_string( value.accumulators ) + ">;\n\t.reg "
			    + std::string( cycle( value.a_types, index / 2 ) )
			    + " %wa<4>;\n\t.reg .b64 %wdesc_a, %wdesc_b;\n\t.reg .b32 %wmeta;\n";
			const auto accumulators = value.accumulators;
			item.body = [ accumulators, mma, wait ]( const form&, std::ostream& out )
			{
				out << "\tmov.b64 %wdesc_a, %raw_a;\n\tmov.b64 %wdesc_b, %raw_b;\n"
				    << "\tmov.b32 %wmeta, %c;\n";
				for ( unsigned index = 0; index < 4; ++index )
				{
					out << "\tmov.b32 %wa" << index << ", %a;\n";
				}
				for ( unsigned index = 0; index < accumulators; ++index )
				{
					out << "\tmov.b32 %wd" << index << ", %b;\n";
				}
				out << "\twgmma.fence.sync.aligned;\n\t" << mma
				    << "\n\twgmma.commit_group.sync.aligned;\n\t" << wait << '\n';
				for ( unsigned index = 0; index < accumulators; ++index )
				{
					out << "\txor.b32 %d, %d, %wd" << index << ";\n";
				}
				out << "\tcvt.u64.u32 %value, %d;\n\tst.global.u64 [%out], "
				       "%value;\n";
			};
			return item;
		}
	}

	std::vector<form> wgmma_forms()
	{
		std::vector<form> result;
		result.push_back( synchronization( "wgmma.fence.sync.aligned" ) );
		result.push_back( synchronization( "wgmma.commit_group.sync.aligned" ) );
		result.push_back( synchronization( "wgmma.wait_group.sync.aligned", " 0" ) );
		result.push_back(
		    synchronization( "wgmma.wait_group.sync.aligned", " 4294967295" ) );
		const auto table = variants();
		for ( std::size_t index = 0; index < table.size(); ++index )
		{
			result.push_back( multiply( table[ index ], index ) );
		}
		return result;
	}
}
