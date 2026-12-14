#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		constexpr std::string_view affine
		    = ".func (.param .b32 r) callform_affine(.param .b32 x, .param .b32 y)\n"
		      "{\n\t.reg .b32 %x, %y;\n\tld.param.b32 %x, [x];\n"
		      "\tld.param.b32 %y, [y];\n\tmul.lo.u32 %x, %x, 3;\n"
		      "\tsub.u32 %x, %x, %y;\n\tst.param.b32 [r], %x;\n\tret;\n}\n";

		std::uint64_t affine_value( std::uint64_t x, std::uint64_t y )
		{
			return ( x * 3 - y ) & mask( 32 );
		}

		void register_arguments( std::vector<form>& result )
		{
			const auto type = make_scalar( 'u', 32 );
			auto& item = result.emplace_back(
			    make_form( "call", type, "(%d), callform_affine, (%a, %b)" ) );
			item.module_declarations = std::string( affine );
			item.boundaries = standard_boundaries( 32 );
			item.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return affine_value( values.a, values.b ); } );

			auto& literal = result.emplace_back(
			    make_form( "call", type, "(%d), callform_affine_literal, (%a, 5)" ) );
			literal.module_declarations
			    = ".func (.param .b32 r) callform_affine_literal("
			      ".param .b32 x, .param .b32 y)\n{\n"
			    + std::string( affine.substr( affine.find( "\t.reg" ) ) );
			literal.boundaries = standard_boundaries( 32 );
			literal.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return affine_value( values.a, 5 ); } );
		}

		// ISA 9.7.10 forbids predicated st.param/ld.param on call parameters.
		// Guard the call and result move: a skipped call leaves its result unspecified.
		void write_call_dispatch( std::ostream& out, std::string_view staging,
		    std::string_view call, std::string_view result,
		    std::string_view readback = "\tld.param.b64 %callform_t, [callform_r0];\n" )
		{
			out << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch bra positive;\n"
			    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch bra negative;\n";
			constexpr std::array<std::array<std::string_view, 2>, 3> copies{
			    { { "", "" }, { "positive:\n", "@%guard " },
			        { "negative:\n", "@!%guard " } } };
			for ( const auto& [ label, guard ] : copies )
			{
				out << label << "\t{\n" << staging << '\t' << guard << call << '\n';
				if ( !result.empty() )
				{
					out << readback << '\t' << guard << result << '\n';
				}
				out << "\t}\n\tbra done;\n";
			}
		}

		void indexed_formals( std::vector<form>& result )
		{
			auto& item = result.emplace_back( make_form( "call", make_scalar( 'u', 32 ),
			    "(callform_r0), callform_pick, (pair, quad)" ) );
			item.module_declarations
			    = ".func (.param .b32 r) callform_pick(.param .align 4 .b32 p[2], "
			      ".param .align 4 .b32 q[4]) {\n\t.reg .b32 x, y;\n"
			      "\tld.param.b32 x, p[1];\n\tld.param.b32 y, q[2];\n"
			      "\tsub.u32 x, x, y;\n\tst.param.b32 [r], x;\n\tret;\n}\n";
			item.boundaries = standard_boundaries( 32 );
			item.declarations = "\t.reg .b32 %picked;\n";
			item.body = []( const form& probe, std::ostream& out )
			{
				write_call_dispatch( out,
				    "\t.param .b32 callform_r0;\n\t.param .align 4 .b32 pair[2], "
				    "quad[4];\n"
				    "\tst.param.b32 [pair], %c;\n\tst.param.b32 [pair+4], %a;\n"
				    "\tst.param.b32 [quad], %a;\n\tst.param.b32 [quad+4], %c;\n"
				    "\tst.param.b32 [quad+8], %b;\n\tst.param.b32 [quad+12], %a;\n",
				    probe.instruction, "mov.b32 %d, %picked;",
				    "\tld.param.b32 %picked, [callform_r0];\n" );
				write_result( out, probe );
			};
			item.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return ( values.a - values.b ) & mask( 32 ); } );
		}

		void staged_arguments( std::vector<form>& result )
		{
			const auto type = make_scalar( 'u', 64 );
			auto& item = result.emplace_back( make_form( "call.uni", type,
			    "(callform_r0), callform_shift, (callform_p0, callform_p1)" ) );
			item.module_declarations
			    = ".func (.param .b64 r) callform_shift(.param .b64 x, .param .b32 "
			      "y)\n{\n"
			      "\t.reg .b64 %x, %t;\n\t.reg .b32 %y;\n\tld.param.b64 %x, [x];\n"
			      "\tld.param.b32 %y, [y];\n\tand.b32 %y, %y, 63;\n\tshr.b64 %t, %x, "
			      "%y;\n"
			      "\txor.b64 %t, %t, %x;\n\tst.param.b64 [r], %t;\n\tret;\n}\n";
			item.declarations = "\t.reg .b32 %callform_y;\n\t.reg .b64 %callform_t;\n";
			// call.uni requires a uniform guard, not uniform arguments.
			const auto values = boundary_values( 64, 64 );
			for ( const unsigned guard : { 0u, 1u } )
			{
				for ( const auto a : values )
				{
					for ( const auto b : values )
					{
						item.boundaries.push_back( { a, b, 0, guard } );
					}
				}
				item.boundaries.resize( ( item.boundaries.size() + 31 ) / 32 * 32,
				    input{ 0, 0, 0, guard } );
			}
			item.body = []( const form& staged, std::ostream& out )
			{
				out << "\tcvt.u32.u64 %callform_y, %b;\n";
				write_call_dispatch( out,
				    "\t.param .b64 callform_p0;\n\tst.param.b64 [callform_p0], "
				    "%a;\n"
				    "\t.param .b32 callform_p1;\n\tst.param.b32 [callform_p1], "
				    "%callform_y;\n"
				    "\t.param .b64 callform_r0;\n",
				    staged.instruction, "mov.b64 %d, %callform_t;" );
				write_result( out, staged );
			};
			item.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return ( values.a >> ( values.b & 63 ) ) ^ values.a; } );
		}

		struct scalar_target
		{
			unsigned bits;
			std::string width = std::to_string( bits );
			std::string word = ".b" + width;
			std::string name = "callform_cached_" + width;
			std::string declaration = ".func (.param " + word + " r) " + name
			    + "(.param " + word + " x)\n{\n\t.reg " + word + " %x;\n" + "\tld.param"
			    + word + " %x, [x];\n\tmul.lo.u" + width + " %x, %x, 3;\n\tadd.u"
			    + width + " %x, %x, 11;\n" + "\tst.param" + word
			    + " [r], %x;\n\tret;\n}\n";
		};

		void cached_arguments( std::vector<form>& result )
		{
			constexpr std::array stores{ ".wb", ".cg", ".cs", ".wt" };
			constexpr std::array loads{ ".ca", ".cg", ".cs", ".lu", ".cv" };
			static const std::array targets{ scalar_target{ 32 }, scalar_target{ 64 } };
			for ( const auto& target : targets )
			{
				const auto bits = target.bits;
				const auto& width = target.width;
				const auto& word = target.word;
				const auto& name = target.name;
				const auto add = [ & ]( std::string store, std::string load,
				                     bool probing_store, bool indirect )
				{
					auto& item = result.emplace_back(
					    make_form( "call", make_scalar( 'b', bits ),
					        "(callform_r0), " + ( indirect ? "%generic" : name )
					            + ", (callform_p0)"
					            + ( indirect ? ", callform_proto" : "" ) ) );
					item.spelling = probing_store ? store : load;
					item.shared_declaration = target.declaration;
					item.declarations = "\t.reg " + word + " %callform_t;\n";
					if ( indirect )
					{
						item.declarations
						    += "\tcallform_proto: .callprototype (.param "
						    + word + " _) _ (.param " + word + " _);\n";
					}
					item.body = [ &word, &name, indirect, store, load ](
					                const form& probe, std::ostream& out )
					{
						if ( indirect )
						{
							out << "\tmov.u64 %generic, " << name
							    << ";\n";
						}
						write_call_dispatch( out,
						    "\t.param " + word + " callform_p0;\n\t.param "
						        + word + " callform_r0;\n\t" + store
						        + " [callform_p0], %a;\n",
						    probe.instruction,
						    "mov" + word + " %d, %callform_t;",
						    "\t" + load
						        + " %callform_t, [callform_r0];\n" );
						write_result( out, probe );
					};
					// Preserve raw bits even for .f transfers; include a low-half carry.
					for ( const auto value : boundary_values( bits, bits ) )
					{
						item.boundaries.push_back( { value, 0, 0, 0 } );
						item.boundaries.push_back( { value, 0, 0, 1 } );
					}
					item.boundaries.push_back(
					    { 0x81234567ffffffffULL, 0, 0, 1 } );
					item.reference = lane_reference(
					    []( const form&, const input& values, std::size_t )
					    { return 3 * values.a + 11; } );
				};
				for ( const char kind : { 'b', 'u', 's', 'f' } )
				{
					const auto type = std::string( "." ) + kind + width;
					for ( const std::string space :
					    { ".param", ".weak.param" } )
					{
						add( "st" + space + type, "ld.param" + word, true,
						    false );
						add( "st" + space + "::func" + type,
						    "ld.param" + word, true, false );
						add( "st.param" + word,
						    "ld" + space + "::func" + type, false, false );
						for ( std::size_t i = 0; i < stores.size(); ++i )
						{
							add( "st" + space + stores[ i ] + type,
							    "ld" + space + loads[ i ] + type, true,
							    false );
							add( "st" + space + "::func" + stores[ i ]
							        + type,
							    "ld" + space + loads[ i + 1 ] + type,
							    true,
							    i == 0 && kind == 'b'
							        && space == ".param" );
						}
						for ( const auto cache : loads )
						{
							add( "st.param" + word,
							    "ld" + space + "::func" + cache + type,
							    false, false );
						}
					}
				}
			}
		}

		struct cached_piece
		{
			unsigned bits;
			unsigned count;
			bool sign;
			bool store;

			[[nodiscard]] unsigned slot_bits() const
			{
				return std::max( 32u, bits * count );
			}

			[[nodiscard]] unsigned lanes() const
			{
				return slot_bits() / bits;
			}
		};

		// Use a different canary in each half. Only one side of the call uses the
		// tested layout, so opposite packing errors cannot cancel each other out.
		constexpr std::uint64_t low_key = 0xd63c8b75a024f19eULL;
		constexpr std::uint64_t high_key = 0x452db78093ef610cULL;

		std::uint64_t piece_value(
		    cached_piece piece, const input& values, std::size_t thread )
		{
			if ( piece.slot_bits() == 128 )
			{
				return thread % 2 == 0 ? values.a ^ low_key : values.b ^ high_key;
			}
			if ( piece.bits == 32 )
			{
				return values.a ^ low_key;
			}

			// Each narrow element travels through a full 32-bit caller register.
			if ( piece.store )
			{
				std::uint64_t packed = 0;
				for ( unsigned i = 0; i < piece.lanes(); ++i )
				{
					const auto source = i < 2 ? values.a : values.b;
					const auto lane = source >> ( 32 * ( i % 2 ) );
					packed |= ( lane & mask( piece.bits ) )
					    << ( piece.bits * i );
				}
				return ( packed ^ low_key ) & mask( piece.slot_bits() );
			}
			const auto pair = piece.lanes() == 4 ? thread % 2 : 0;
			const auto packed = ( values.a ^ low_key ) >> ( 2 * piece.bits * pair );
			const auto low = extend( packed, piece.bits, piece.sign );
			const auto high = extend( packed >> piece.bits, piece.bits, piece.sign );
			return ( low & mask( 32 ) ) | ( high << 32 );
		}

		std::string piece_transfers( cached_piece piece, const std::string& opcode )
		{
			std::string result;
			for ( unsigned first = 0; first < piece.lanes(); first += piece.count )
			{
				std::string regs;
				if ( piece.bits == 128 )
				{
					regs = "%wide";
				}
				else if ( piece.bits == 64 )
				{
					regs = piece.store ? "{%a, %b}" : "{%lo, %hi}";
				}
				else
				{
					for ( unsigned i = 0; i < piece.count; ++i )
					{
						regs += ( i == 0 ? "%e" : ", %e" )
						    + std::to_string( first + i );
					}
					if ( piece.count > 1 )
					{
						regs = "{" + regs + "}";
					}
				}
				std::string address = piece.store ? "[callform_p0" : "[callform_r0";
				if ( first != 0 )
				{
					address += "+" + std::to_string( first * piece.bits / 8 );
				}
				address += "]";
				result += "\t" + opcode + " "
				    + ( piece.store ? address + ", " + regs
				                    : regs + ", " + address )
				    + ";\n";
			}
			return result;
		}

		struct piece_target
		{
			unsigned bits;
			std::string name = "callform_piece_" + std::to_string( bits );
			std::string size = std::to_string( bits / 8 );
			std::string param = ".param .align " + size + " .b8 ";
			std::string extent = "[" + size + "]";
			std::string word = bits == 32 ? ".b32" : ".b64";
			std::string whole = bits == 128 ? ".v2.b64" : word;
			std::string regs = bits == 128 ? "{%lo, %hi}" : "%lo";
			std::string declaration = ".func (" + param + "r" + extent + ") " + name
			    + "(" + param + "x" + extent + ")\n{\n\t.reg " + word
			    + ( bits == 128 ? " %lo, %hi;\n" : " %lo;\n" ) + "\tld.param" + whole
			    + " " + regs + ", [x];\n\txor" + word + " %lo, %lo, "
			    + std::to_string( low_key & mask( std::min( bits, 64u ) ) ) + ";\n"
			    + ( bits == 128
			            ? "\txor.b64 %hi, %hi, " + std::to_string( high_key ) + ";\n"
			            : "" )
			    + "\tst.param" + whole + " [r], " + regs + ";\n\tret;\n}\n";
		};

		void piece_probe(
		    std::vector<form>& result, cached_piece piece, std::string opcode )
		{
			static const piece_target slot32{ 32 }, slot64{ 64 }, slot128{ 128 };
			const auto bits = piece.slot_bits();
			const auto& target = bits == 128 ? slot128 : bits == 64 ? slot64 : slot32;
			auto& item = result.emplace_back( make_form( "call", make_scalar( 'b', 64 ),
			    "(callform_r0), " + target.name + ", (callform_p0)" ) );
			item.spelling = std::move( opcode );
			item.shared_declaration = target.declaration;
			item.declarations = "\t.reg .b64 %lo, %hi;\n\t.reg .pred %odd;\n";
			if ( piece.bits < 64 )
			{
				item.declarations += "\t.reg .b32 %e<4>;\n";
			}
			else if ( piece.bits == 128 )
			{
				item.declarations += "\t.reg .b128 %wide;\n";
			}
			item.body = [ piece, &target ]( const form& probe, std::ostream& out )
			{
				const auto& param = target.param;
				const auto& extent = target.extent;
				const auto& whole = target.whole;
				const bool split = piece.slot_bits() == 128
				    || ( !piece.store && piece.lanes() == 4 );
				if ( split )
				{
					out << "\tand.b32 %temp, %index, 1;\n"
					       "\tsetp.ne.u32 %odd, %temp, 0;\n";
				}
				std::string staging = "\t" + param + "callform_p0" + extent
				    + ";\n\t" + param + "callform_r0" + extent + ";\n";
				std::string readback;
				if ( piece.store )
				{
					if ( piece.bits == 128 )
					{
						out << "\tmov.b128 %wide, {%a, %b};\n";
					}
					else if ( piece.bits < 64 )
					{
						out << "\tmov.b64 {%e0, %e1}, %a;\n";
						if ( piece.lanes() == 4 )
						{
							out << "\tmov.b64 {%e2, %e3}, %b;\n";
						}
					}
					staging += piece_transfers( piece, probe.spelling );
					readback = "\tld.param" + whole
					    + ( split                         ? " {%lo, %hi}"
					            : piece.slot_bits() == 32 ? " %temp"
					                                      : " %lo" )
					    + ", [callform_r0];\n";
				}
				else
				{
					if ( piece.slot_bits() == 32 )
					{
						out << "\tcvt.u32.u64 %temp, %a;\n";
					}
					staging += "\tst.param" + whole + " [callform_p0], "
					    + ( piece.slot_bits() == 128      ? "{%a, %b}"
					            : piece.slot_bits() == 32 ? "%temp"
					                                      : "%a" )
					    + ";\n";
					readback = piece_transfers( piece, probe.spelling );
				}
				// A skipped call has no defined result to pack.
				write_call_dispatch(
				    out, staging, probe.instruction, "bra consume;", readback );
				out << "consume:\n";
				if ( !piece.store && piece.bits < 64 )
				{
					out << "\tmov.b64 %lo, {%e0, %e1};\n";
					if ( split )
					{
						out << "\tmov.b64 %hi, {%e2, %e3};\n";
					}
				}
				if ( split )
				{
					out << "\tselp.b64 %d, %hi, %lo, %odd;\n";
				}
				else if ( piece.store && piece.slot_bits() == 32 )
				{
					out << "\tcvt.u64.u32 %d, %temp;\n";
				}
				else
				{
					out << "\tmov.b64 %d, %lo;\n";
				}
				write_result( out, probe );
			};
			// Repeat each pair on both parities for each guard. Include raw floating
			// payloads (NaNs, signed zero) and different truncated bytes per register.
			for ( const auto guard : { 0u, 1u } )
			{
				item.boundaries.insert( item.boundaries.end(), 2,
				    input{
				        0x9bac7f12456780efULL, 0x30fe91a5d206fb48ULL, 0, guard } );
				item.boundaries.insert( item.boundaries.end(), 2,
				    input{
				        0x7ff8000180000000ULL, 0x800000007fc03456ULL, 0, guard } );
				item.boundaries.insert( item.boundaries.end(), 2,
				    input{ low_key ^ 0x7ff8000180000000ULL,
				        high_key ^ 0x800000007fc03456ULL, 0, guard } );
			}
			item.reference = lane_reference(
			    [ piece ]( const form&, const input& values, std::size_t thread )
			    { return piece_value( piece, values, thread ); } );
		}

		void cached_pieces( std::vector<form>& result )
		{
			const auto add = [ & ]( char kind, unsigned bits, unsigned count )
			{
				const auto suffix
				    = ( count == 1 ? "" : ".v" + std::to_string( count ) )
				    + std::string( "." ) + kind + std::to_string( bits );
				for ( const std::string space : { ".param", ".weak.param" } )
				{
					for ( const auto cache :
					    { "", ".wb", ".cg", ".cs", ".wt" } )
					{
						for ( const auto window : { "", "::func" } )
						{
							auto opcode = "st" + space + window + cache
							    + suffix;
							// These stores are paired with independent vector loads in wide_arguments.
							if ( opcode == "st.param.b128"
							    || opcode == "st.weak.param.b128"
							    || opcode == "st.weak.param::func.b128"
							    || opcode == "st.weak.param.v2.b64" )
							{
								continue;
							}
							piece_probe( result,
							    { bits, count, kind == 's', true },
							    std::move( opcode ) );
						}
					}
					if ( bits != 128 )
					{
						for ( const auto cache :
						    { "", ".ca", ".cg", ".cs", ".lu", ".cv" } )
						{
							piece_probe( result,
							    { bits, count, kind == 's', false },
							    "ld" + space + "::func" + cache
							        + suffix );
						}
					}
				}
			};
			for ( const char kind : { 'b', 'u', 's', 'f' } )
			{
				if ( kind != 'f' )
				{
					for ( const auto bits : { 8u, 16u } )
					{
						add( kind, bits, 1 );
						add( kind, bits, 2 );
						add( kind, bits, 4 );
					}
				}
				add( kind, 32, 2 );
				add( kind, 32, 4 );
				add( kind, 64, 2 );
			}
			add( 'b', 128, 1 );
		}

		// The sm_120 driver JIT loses the upper half on by-value ld.param.b128.
		// Read both lanes with vector loads, independently of each store's width.
		void wide_arguments( std::vector<form>& result )
		{
			struct access
			{
				std::string space;
				bool wide_store;
			};
			enum class slot
			{
				bytes,
				scalar
			};
			const auto add = [ & ]( const std::string& name, const access& caller,
			                     const access& callee, slot shape = slot::bytes )
			{
				auto& item = result.emplace_back(
				    make_form( "call", make_scalar( 'b', 64 ),
				        "(callform_r0), " + name + ", (callform_p0)" ) );
				item.spelling = "st" + caller.space
				    + ( caller.wide_store ? ".b128" : ".v2.b64" );
				item.module_declarations
				    = ( shape == slot::scalar
				              ? ".func (.param .b128 r) " + name
				                  + "(.param .b128 x)\n"
				              : ".func (.param .align 16 .b8 r[16]) " + name
				                  + "(.param .align 16 .b8 x[16])\n" )
				    + "{\n\t.reg .b64 %lo, %hi;\n"
				    + ( callee.wide_store ? "\t.reg .b128 %wide;\n" : "" ) + "\tld"
				    + callee.space
				    + ".v2.b64 {%lo, %hi}, [x];\n"
				      "\tadd.u64 %lo, %lo, 17;\n\txor.b64 %hi, %hi, 0x5a5a5a5a;\n"
				    + ( callee.wide_store ? "\tmov.b128 %wide, {%lo, %hi};\n" : "" )
				    + "\tst" + callee.space
				    + ( callee.wide_store ? ".b128 [r], %wide;\n"
				                          : ".v2.b64 [r], {%lo, %hi};\n" )
				    + "\tret;\n}\n";
				item.declarations = "\t.reg .b64 %lo, %hi;\n";
				if ( caller.wide_store )
				{
					item.declarations += "\t.reg .b128 %wide;\n";
				}
				item.boundaries = standard_boundaries( 64 );
				item.body
				    = [ caller, shape ]( const form& probe, std::ostream& out )
				{
					out << "\tor.b64 %hi, %b, 1;\n\txor.b64 %hi, %hi, %a;\n";
					if ( caller.wide_store )
					{
						out << "\tmov.b128 %wide, {%a, %hi};\n";
					}
					write_call_dispatch( out,
					    ( shape == slot::scalar
					            ? "\t.param .b128 callform_p0;\n"
					              "\t.param .b128 callform_r0;\n\t"
					            : "\t.param .align 16 .b8 callform_p0[16];\n"
					              "\t.param .align 16 .b8 "
					              "callform_r0[16];\n\t" )
					        + probe.spelling
					        + ( caller.wide_store
					                ? " [callform_p0], %wide;\n"
					                : " [callform_p0], {%a, %hi};\n" ),
					    probe.instruction, "sub.u64 %d, %lo, %hi;",
					    "\tld" + caller.space
					        + ".v2.b64 {%lo, %hi}, [callform_r0];\n" );
					write_result( out, probe );
				};
				item.reference = lane_reference(
				    []( const form&, const input& values, std::size_t )
				    {
					    const auto high = values.a ^ ( values.b | 1 );
					    return ( values.a + 17 ) - ( high ^ 0x5a5a5a5a );
				    } );
			};
			add( "callform_wide", { ".param", true }, { ".param::func", true } );
			add( "callform_wide_weak", { ".weak.param", true },
			    { ".weak.param::func", true } );
			add( "callform_wide_input", { ".weak.param", false }, { ".param", true } );
			add( "callform_wide_slots", { ".weak.param::func", true },
			    { ".weak.param::func", false } );
			add( "callform_wide_scalar", { ".param", true }, { ".param", true },
			    slot::scalar );
		}

		void aggregate_argument( std::vector<form>& result )
		{
			const auto type = make_scalar( 'u', 32 );
			auto& item = result.emplace_back( make_form(
			    "call", type, "(%d), callform_bytes, (callform_aggregate)" ) );
			item.module_declarations
			    = ".func (.param .b32 r) callform_bytes(.param .align 8 .b8 "
			      "aggregate[8])\n{\n"
			      "\t.reg .b16 %high;\n\t.reg .b32 %word, %byte, %wide;\n"
			      "\tld.param.b16 %high, [aggregate+2];\n\tld.param.b32 %word, "
			      "[aggregate+4];\n"
			      "\tld.param.u8 %byte, [aggregate+5];\n\tcvt.u32.u16 %wide, %high;\n"
			      "\tshl.b32 %wide, %wide, 8;\n\txor.b32 %word, %word, %wide;\n"
			      "\tadd.u32 %word, %word, %byte;\n\tst.param.b32 [r], "
			      "%word;\n\tret;\n}\n";
			item.declarations
			    = "\t.reg .b16 %callform_h<2>;\n\t.reg .b32 %callform_w;\n";
			item.boundaries = standard_boundaries( 32 );
			item.body = []( const form& staged, std::ostream& out )
			{
				out << "\tcvt.u16.u32 %callform_h0, %b;\n\tshr.b32 %callform_w, "
				       "%b, 16;\n"
				    << "\tcvt.u16.u32 %callform_h1, %callform_w;\n";
				write_call_dispatch( out,
				    "\t.param .align 8 .b8 callform_aggregate[8];\n"
				    "\tst.param.b32 [callform_aggregate], %a;\n"
				    "\tst.param.b16 [callform_aggregate+4], %callform_h0;\n"
				    "\tst.param.b16 [callform_aggregate+6], %callform_h1;\n",
				    staged.instruction, {} );
				write_result( out, staged );
			};
			item.reference = lane_reference(
			    []( const form&, const input& values, std::size_t )
			    {
				    const auto high = ( values.a >> 16 ) & 0xffff;
				    const auto word = values.b & mask( 32 );
				    const auto byte = ( values.b >> 8 ) & 0xff;
				    return ( ( word ^ ( high << 8 ) ) + byte ) & mask( 32 );
			    } );
		}

		// ISA 5.1.6.4: mov exposes a local copy of a device formal. Observe the
		// bytes through the other access path, never the numeric local address.
		void formal_addresses( std::vector<form>& result )
		{
			const auto type = make_scalar( 'u', 32 );
			auto& scalar = result.emplace_back( make_form(
			    "call", type, "(callform_r0), callform_local_word, (callform_p0)" ) );
			scalar.module_declarations
			    = ".func (.param .b32 r) callform_local_word(.param .b32 x)\n{\n"
			      "\t.reg .b32 %src, %v; .reg .b64 %dst; .reg .pred %zero;\n"
			      "\tmov.u32 %src, x;\n\tld.local.b32 %v, [%src];\n"
			      "\tsetp.eq.u32 %zero, %v, 0;\n\tadd.u32 %v, %v, 3;\n"
			      "\tst.local.b32 [%src], %v;\n\tld.param.b32 %v, [x];\n"
			      "\tst.param.b32 [r], %v;\n\t@%zero ret;\n"
			      "\tmov.u64 %dst, r;\n\tld.local.b32 %v, [%dst];\n"
			      "\txor.b32 %v, %v, 17;\n\tst.local.b32 [%dst], %v;\n\tret;\n}\n";
			scalar.boundaries = standard_boundaries( 32 );
			scalar.body = []( const form& probe, std::ostream& out )
			{
				write_call_dispatch( out,
				    "\t.param .b32 callform_p0;\n\t.param .b32 callform_r0;\n"
				    "\tst.param.b32 [callform_p0], %a;\n",
				    probe.instruction, "mov.b32 %d, %temp;",
				    "\tld.param.b32 %temp, [callform_r0];\n" );
				write_result( out, probe );
			};
			scalar.reference = lane_reference(
			    []( const form&, const input& values, std::size_t )
			    {
				    const auto word = values.a & mask( 32 );
				    return ( word + 3 ) ^ ( word == 0 ? 0u : 17u );
			    } );

			auto& array = result.emplace_back( make_form(
			    "call", type, "(callform_r0), callform_local_words, (callform_p0)" ) );
			array.module_declarations
			    = ".func (.param .align 4 .b8 r[12]) callform_local_words("
			      ".param .align 4 .b8 x[12])\n{\n"
			      "\t.reg .b64 %src; .reg .b32 %dst, %a, %b, %c;\n"
			      "\tmov.u64 %src, x;\n\tld.local.b32 %a, [%src];\n"
			      "\tld.local.b32 %c, [%src+8];\n"
			      "\txor.b32 %c, %c, 0x5a5a5a5a;\n\tst.local.b32 [%src+8], %c;\n"
			      "\tmov.u64 %src, x;\n\tld.local.b32 %b, [%src+4];\n"
			      "\tld.param.b32 %c, [x+8];\n\tst.param.b32 [r], %c;\n"
			      "\tst.param.b32 [r+4], %a;\n\tmov.u32 %dst, r;\n"
			      "\tld.local.b32 %a, [%dst+4];\n\tadd.u32 %b, %b, %a;\n"
			      "\tst.local.b32 [%dst+8], %b;\n\tret;\n}\n";
			array.declarations = "\t.reg .b32 %first, %second, %third;\n";
			array.boundaries = standard_boundaries( 32 );
			array.body = []( const form& probe, std::ostream& out )
			{
				write_call_dispatch( out,
				    "\t.param .align 4 .b8 callform_p0[12];\n"
				    "\t.param .align 4 .b8 callform_r0[12];\n"
				    "\tst.param.b32 [callform_p0], %a;\n"
				    "\tst.param.b32 [callform_p0+4], %b;\n"
				    "\tst.param.b32 [callform_p0+8], %c;\n",
				    probe.instruction, "bra consume;",
				    "\tld.param.b32 %first, [callform_r0];\n"
				    "\tld.param.b32 %second, [callform_r0+4];\n"
				    "\tld.param.b32 %third, [callform_r0+8];\n" );
				out << "consume:\n\txor.b32 %d, %first, %second;\n"
				       "\tadd.u32 %d, %d, %third;\n";
				write_result( out, probe );
			};
			array.reference = lane_reference(
			    []( const form&, const input& values, std::size_t )
			    {
				    return ( values.c ^ 0x5a5a5a5a ^ values.a )
				        + ( values.b + values.a );
			    } );
		}

		void recursive_and_narrow( std::vector<form>& result )
		{
			const auto word = make_scalar( 'u', 32 );
			auto& sum = result.emplace_back(
			    make_form( "call", word, "(%d), callform_sum, (%callform_n)" ) );
			sum.module_declarations
			    = ".func (.param .b32 r) callform_sum(.param .b32 n)\n{\n"
			      "\t.reg .b32 %n, %rest;\n\t.reg .pred %done;\n\tld.param.b32 %n, "
			      "[n];\n"
			      "\tsetp.eq.u32 %done, %n, 0;\n\t@%done bra finish;\n"
			      "\t{\n\t.param .b32 param0;\n\t.param .b32 retval0;\n"
			      "\tsub.u32 %rest, %n, 1;\n\tst.param.b32 [param0], %rest;\n"
			      "\tcall.uni (retval0), callform_sum, (param0);\n"
			      "\tld.param.b32 %rest, [retval0];\n\t}\n\tadd.u32 %n, %n, %rest;\n"
			      "finish:\n\tst.param.b32 [r], %n;\n\tret;\n}\n";
			sum.declarations = "\t.reg .b32 %callform_n;\n";
			sum.boundaries = standard_boundaries( 32 );
			sum.body = []( const form& staged, std::ostream& out )
			{
				out << "\tand.b32 %callform_n, %a, 15;\n";
				write_standard_body( staged, out );
			};
			sum.reference = lane_reference(
			    []( const form&, const input& values, std::size_t )
			    {
				    const auto n = values.a & 15;
				    return n * ( n + 1 ) / 2;
			    } );

			const auto half = make_scalar( 'u', 16 );
			auto& narrow = result.emplace_back(
			    make_form( "call", half, "(%d), callform_half, (%a)" ) );
			narrow.module_declarations
			    = ".func (.param .b16 r) callform_half(.param .b16 x)\n{\n"
			      "\t.reg .b16 %x;\n\tld.param.b16 %x, [x];\n\tadd.u16 %x, %x, "
			      "0x8001;\n"
			      "\tst.param.b16 [r], %x;\n\tret;\n}\n";
			narrow.boundaries = standard_boundaries( 16 );
			narrow.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return ( values.a + 0x8001 ) & 0xffff; } );

			auto& empty
			    = result.emplace_back( make_form( "call", word, "callform_nothing" ) );
			empty.module_declarations = ".func callform_nothing()\n{\n\tret;\n}\n";
			empty.boundaries = standard_boundaries( 32 );
			empty.reference
			    = []( const form& item, std::span<const input>, std::size_t, unsigned )
			{ return output_sentinel & mask( item.destination_bits ); };
		}

		void variable_bases( std::vector<form>& result )
		{
			static constexpr std::uint32_t table[]{
			    0x01234567u, 0x89abcdefu, 0xfffffffeu, 7u };
			const auto type = make_scalar( 'u', 32 );
			auto& fixed = result.emplace_back(
			    make_form( "ld.global", type, "%d, [callform_table+4]" ) );
			fixed.spelling = "ld.global.u32";
			fixed.instruction = "ld.global.u32 %d, [callform_table+4];";
			fixed.module_declarations
			    = ".global .align 4 .u32 callform_table[4] = { 0x01234567, "
			      "0x89abcdef, -2, 7 };\n";
			fixed.boundaries = standard_boundaries( 32 );
			fixed.reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return std::uint64_t{ table[ 1 ] }; } );

			auto& indexed = result.emplace_back(
			    make_form( "mov.u64", type, "%global, callform_bytes_table" ) );
			indexed.instruction = "ld.global.u32 %d, [%global];";
			indexed.module_declarations
			    = ".visible .global .align 8 .b8 callform_bytes_table[] = "
			      "{ 0x67, 0x45, 0x23, 0x01, 0xef, 0xcd, 0xab, 0x89, "
			      "0xfe, 0xff, 0xff, 0xff, 7, 0, 0, 0 };\n";
			indexed.boundaries = standard_boundaries( 32 );
			indexed.body = []( const form& item, std::ostream& out )
			{
				out << "\tand.b64 %memory, %raw_a, 12;\n\tmov.u64 %global, "
				       "callform_bytes_table;\n"
				    << "\tadd.u64 %global, %global, %memory;\n";
				write_standard_body( item, out );
			};
			indexed.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return std::uint64_t{ table[ ( values.a >> 2 ) & 3 ] }; } );

			auto& local = result.emplace_back(
			    make_form( "ld.local.u32", type, "%d, [callform_spill+8]" ) );
			local.declarations = "\t.local .align 8 .b8 callform_spill[16];\n";
			local.boundaries = standard_boundaries( 32 );
			local.body = []( const form& item, std::ostream& out )
			{
				out << "\tst.local.u32 [callform_spill+8], %a;\n";
				write_standard_body( item, out );
			};
			local.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return values.a & mask( 32 ); } );
		}
	}

	namespace
	{
		// A named vector is one operand, including in the indirect prototype. Bias
		// one lane before the ordered fold so reversing both ABI directions is visible.
		void vector_register_calls( std::vector<form>& result )
		{
			for ( const auto lanes : { 2u, 4u } )
			{
				for ( const auto bits : { 32u, lanes == 4 ? 16u : 64u } )
				{
					const auto width = std::to_string( bits );
					const auto shape
					    = "v" + std::to_string( lanes ) + "b" + width;
					const auto reg
					    = ".reg .v" + std::to_string( lanes ) + " .b" + width;
					const auto word = ".b" + width;
					for ( const bool indirect : { false, true } )
					{
						const auto name = "callform_" + shape
						    + ( indirect ? "_indirect" : "_direct" );
						auto& item = result.emplace_back( make_form( "call",
						    make_scalar( 'b', bits ),
						    "(%dst), " + ( indirect ? "%generic" : name )
						        + ", (%src)"
						        + ( indirect ? ", proto" : "" ) ) );
						item.module_declarations = ".func (" + reg + " r) "
						    + name + "(" + reg + " v)\n{\n\tadd.u" + width
						    + " r.x, v." + ( lanes == 4 ? "w" : "y" )
						    + ", 7;\n";
						if ( lanes == 4 )
						{
							item.module_declarations += "\tmov" + word
							    + " r.y, v.z;\n\tmov" + word
							    + " r.z, v.y;\n\tmov" + word
							    + " r.w, v.x;\n";
						}
						else
						{
							item.module_declarations
							    += "\tmov" + word + " r.y, v.x;\n";
						}
						item.module_declarations += "\tret;\n}\n";
						item.declarations = "\t" + reg + " %src, %dst;\n";
						if ( indirect )
						{
							item.declarations
							    += "\tproto: .callprototype (" + reg
							    + " _) _ (" + reg + " _);\n";
						}
						item.boundaries = standard_boundaries( bits );
						item.body
						    = [ lanes, word, width, name, indirect ](
						          const form& probe, std::ostream& out )
						{
							out << "\tmov" << word << " %src.x, %a;\n"
							    << "\tmov" << word << " %src.y, %b;\n";
							if ( lanes == 4 )
							{
								out << "\tmov" << word
								    << " %src.z, %c;\n"
								    << "\tmov" << word
								    << " %src.w, 0xb041;\n";
							}
							if ( indirect )
							{
								out << "\tmov.u64 %generic, "
								    << name << ";\n";
							}
							write_call_dispatch( out, {},
							    probe.instruction, "bra consume;", {} );
							out << "consume:\n\tsub.u" << width
							    << " %d, %dst.x, %dst.y;\n";
							if ( lanes == 4 )
							{
								out << "\txor" << word
								    << " %d, %d, %dst.z;\n"
								    << "\tadd.u" << width
								    << " %d, %d, %dst.w;\n";
							}
							write_result( out, probe );
						};
						item.reference = lane_reference(
						    [ lanes ]( const form&, const input& values,
						        std::size_t )
						    {
							    return lanes == 2
							        ? values.b + 7 - values.a
							        : ( ( 0xb041u + 7 - values.c )
							              ^ values.b )
							            + values.a;
						    } );
					}
				}
			}
		}

		void unsized_arguments( std::vector<form>& result )
		{
			const auto type = make_scalar( 'u', 32 );
			auto& item = result.emplace_back( make_form(
			    "call", type, "(callform_r0), callform_tail, (n12, words)" ) );
			// Bound each access by the actual argument, not the module's largest array.
			item.module_declarations
			    = ".func (.param .b32 r) callform_tail(.param .b32 n, "
			      ".param .align 4 .b8 bytes[])\n{\n"
			      "\t.reg .b32 %n, %v, %t; .reg .pred %done;\n"
			      "\tld.param.b32 %n, [n];\n\tadd.u32 %v, %n, 11;\n"
			      "\tsetp.eq.u32 %done, %n, 0;\n\t@%done bra finish;\n"
			      "\tld.param.b32 %t, [bytes];\n\txor.b32 %v, %v, %t;\n"
			      "\tsetp.eq.u32 %done, %n, 4;\n\t@%done bra finish;\n"
			      "\tld.param.b32 %t, [bytes+4];\n\tadd.u32 %v, %v, %t;\n"
			      "\tld.param.b32 %t, [bytes+8];\n\txor.b32 %v, %v, %t;\n"
			      "finish:\n\tst.param.b32 [r], %v;\n\tret;\n}\n";
			item.declarations = "\t.reg .b32 %empty, %single, %triple;\n";
			item.boundaries = standard_boundaries( 32 );
			item.body = []( const form& probe, std::ostream& out )
			{
				out << "\t{\n\t.param .b32 n0, r0;\n\tst.param.b32 [n0], 0;\n"
				       "\tcall (r0), callform_tail, (n0);\n"
				       "\tld.param.b32 %empty, [r0];\n\t}\n"
				       "\t{\n\t.param .b32 n4, r4;\n\t.param .align 4 .b8 "
				       "word[4];\n"
				       "\tst.param.b32 [n4], 4;\n\tst.param.b32 [word], %b;\n"
				       "\tcall (r4), callform_tail, (n4, word);\n"
				       "\tld.param.b32 %single, [r4];\n\t}\n";
				write_call_dispatch( out,
				    "\t.param .b32 n12, callform_r0;\n"
				    "\t.param .align 4 .b8 words[12];\n\tst.param.b32 [n12], 12;\n"
				    "\tst.param.b32 [words], %a;\n\tst.param.b32 [words+4], %b;\n"
				    "\tst.param.b32 [words+8], %c;\n",
				    probe.instruction, "bra consume;",
				    "\tld.param.b32 %triple, [callform_r0];\n" );
				out << "consume:\n\tsub.u32 %d, %empty, %single;\n"
				       "\tadd.u32 %d, %d, %triple;\n";
				write_result( out, probe );
			};
			item.reference = lane_reference(
			    []( const form&, const input& values, std::size_t )
			    {
				    return 11 - ( 15 ^ values.b )
				        + ( ( ( 23 ^ values.a ) + values.b ) ^ values.c );
			    } );

			auto& omitted = result.emplace_back(
			    make_form( "call", type, "(callform_r0), callform_empty, (fixed)" ) );
			omitted.module_declarations
			    = ".func (.param .b32 r) callform_empty(.param .b32 x, "
			      ".param .align 4 .b8 bytes[])\n{\n"
			      "\t.reg .b32 %v;\n\tld.param.b32 %v, [x];\n"
			      "\tnot.b32 %v, %v;\n\tst.param.b32 [r], %v;\n\tret;\n}\n";
			omitted.boundaries = standard_boundaries( 32 );
			omitted.body = []( const form& probe, std::ostream& out )
			{
				write_call_dispatch( out,
				    "\t.param .b32 fixed, callform_r0;\n\tst.param.b32 [fixed], "
				    "%a;\n",
				    probe.instruction, "mov.b32 %d, %temp;",
				    "\tld.param.b32 %temp, [callform_r0];\n" );
				write_result( out, probe );
			};
			omitted.reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return ~values.a; } );
		}

		// ISA 6.4.2: the signed index plus its addend is scaled in elements, not bytes.
		void indexed_parameters( std::vector<form>& result )
		{
			for ( const bool vector : { false, true } )
			{
				auto& item = result.emplace_back(
				    make_form( vector ? "ld.param::entry.v2.u16" : "ld.param.u16",
				        make_scalar( 'b', 32 ),
				        vector ? "{%low, %high}, payload[%slot+1]"
				               : "%d, payload[%temp]" ) );
				item.parameter_type = "align 8 .u16";
				item.parameter_elements = 4;
				item.boundaries = standard_boundaries( 32 );
				if ( vector )
				{
					item.declarations
					    = "\t.reg .s16 %slot;\n\t.reg .b16 %low, %high;\n";
				}
				item.body = [ vector ]( const form& probe, std::ostream& out )
				{
					if ( !vector )
					{
						out << "\tand.b32 %temp, %a, 3;\n";
						write_standard_body( probe, out );
						return;
					}
					out << "\tand.b32 %temp, %a, 2;\n"
					       "\tsub.u32 %temp, %temp, 1;\n\tcvt.s16.s32 %slot, "
					       "%temp;\n"
					       "\tmov.b32 {%low, %high}, %d;\n";
					write_dispatch( out, probe.instruction );
					out << "done:\n\tmov.b32 %d, {%low, %high};\n";
					write_value( out, probe );
					out << "\tst.global.u64 [%out], %value;\n";
				};
				item.reference = lane_reference(
				    [ vector ]( const form&, const input& values, std::size_t )
				    {
					    const auto index = values.a & ( vector ? 2 : 3 );
					    return ( parameter_value >> ( 16 * index ) )
					        & mask( vector ? 32 : 16 );
				    } );
			}
		}

		void qualified_parameters( std::vector<form>& result )
		{
			auto& item = result.emplace_back( make_form( "call", make_scalar( 'b', 64 ),
			    "(callform_r0), callform_window, (callform_p0)" ) );
			item.declarations = "\t.reg .b64 %callform_t;\n";
			item.module_declarations
			    = ".func (.param .b64 r) callform_window(.param .b64 ptr)\n{\n"
			      "\t.reg .b64 %ptr; .reg .b32 %lo, %hi;\n"
			      "\tld.param::func.b64 %ptr, [ptr];\n"
			      "\tld.param::entry.v2.b32 {%lo, %hi}, [%ptr];\n"
			      "\tst.param::func.v2.b32 [r], {%hi, %lo};\n\tret;\n}\n";
			item.boundaries = standard_boundaries( 64 );
			item.body = []( const form& probe, std::ostream& out )
			{
				out << "\tmov.b64 %memory, payload;\n";
				write_call_dispatch( out,
				    "\t.param .b64 callform_p0;\n"
				    "\tst.param::func.b64 [callform_p0], %memory;\n"
				    "\t.param .b64 callform_r0;\n",
				    probe.instruction, "mov.b64 %d, %callform_t;" );
				write_result( out, probe );
			};
			item.reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return ( parameter_value << 32 ) | ( parameter_value >> 32 ); } );
		}

		void weak_entry_pointer( std::vector<form>& result )
		{
			auto& item = result.emplace_back( make_form( "call", make_scalar( 'b', 64 ),
			    "(callform_r0), callform_weak_window, (callform_p0)" ) );
			item.spelling = "ld.weak.param::entry.b64";
			item.declarations = "\t.reg .b64 %callform_t;\n";
			item.module_declarations
			    = ".func (.param .b64 r) callform_weak_window(.param .b64 ptr)\n{\n"
			      "\t.reg .b64 %ptr, %word;\n"
			      "\tld.weak.param::func.b64 %ptr, [ptr];\n"
			      "\tld.weak.param::entry.b64 %word, [%ptr];\n"
			      "\tst.weak.param::func.b64 [r], %word;\n\tret;\n}\n";
			item.boundaries = standard_boundaries( 64 );
			item.body = []( const form& probe, std::ostream& out )
			{
				out << "\tmov.b64 %memory, payload;\n";
				write_call_dispatch( out,
				    "\t.param .b64 callform_p0;\n"
				    "\tst.weak.param.b64 [callform_p0], %memory;\n"
				    "\t.param .b64 callform_r0;\n",
				    probe.instruction, "mov.b64 %d, %callform_t;",
				    "\tld.weak.param.b64 %callform_t, [callform_r0];\n" );
				write_result( out, probe );
			};
			item.reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return parameter_value; } );
		}

		// Kernel .param addresses are implementation-specific. Compare the payload
		// reached through each conversion, not the address bits (PTX ISA 9.7.10.22/23).
		void parameter_window( std::vector<form>& result )
		{
			const auto add
			    = [ & ]( std::string_view instruction, std::string_view suffix,
			          unsigned bits, std::uint64_t expected )
			{
				auto& item = result.emplace_back( make_form(
				    std::string( instruction.substr( 0, instruction.find( ' ' ) ) ),
				    make_scalar( 'b', 64 ), "", bits ) );
				item.instruction = std::string( instruction );
				item.declarations = "\t.reg .pred %unset, %differs;\n";
				item.boundaries = standard_boundaries( 64 );
				item.body = [ suffix = std::string( suffix ) ](
				                const form& probe, std::ostream& out )
				{
					out << "\tmov.b64 %memory, payload;\n\tcvta.param.u64 "
					       "%generic, %memory;\n";
					write_dispatch( out, probe.instruction );
					out << "done:\n" << suffix;
					write_value( out, probe );
					out << "\tst.global.u64 [%out], %value;\n";
				};
				item.reference = lane_reference(
				    [ expected ]( const form&, const input&, std::size_t )
				    { return expected; } );
			};
			const auto sentinel = std::to_string( output_sentinel );
			const auto dereference = "\tsetp.eq.b64 %unset, %d, " + sentinel
			    + ";\n\t@!%unset ld.u64 %d, [%d];\n";
			add( "cvta.param.u64 %d, %memory;", dereference, 64, parameter_value );
			add( "cvta.param.u64 %d, payload;", dereference, 64, parameter_value );
			add( "cvta.to.param.u64 %d, %generic;",
			    "\tsetp.eq.b64 %unset, %d, " + sentinel
			        + ";\n\t@%unset bra unset;\n\tsetp.ne.b64 %differs, %d, %memory;\n"
			          "\tld.param.u64 %d, [%d];\n\t@%differs xor.b64 %d, %d, "
			          "1;\nunset:\n",
			    64, parameter_value );
			add( "isspacep.param %d, %generic;", "", 1, 1 );
			add( "isspacep.param %d, %out;", "", 1, 0 );
			add( "ld.param.u32 %d, [%memory+4];", "", 32, parameter_value >> 32 );
			add(
			    "ld.param::entry.u32 %d, [%memory+4];", "", 32, parameter_value >> 32 );
		}
	}

	std::vector<form> call_forms()
	{
		std::vector<form> result;
		register_arguments( result );
		staged_arguments( result );
		indexed_formals( result );
		cached_arguments( result );
		cached_pieces( result );
		wide_arguments( result );
		aggregate_argument( result );
		formal_addresses( result );
		recursive_and_narrow( result );
		variable_bases( result );
		parameter_window( result );
		vector_register_calls( result );
		unsized_arguments( result );
		indexed_parameters( result );
		qualified_parameters( result );
		weak_entry_pointer( result );
		return result;
	}
}
