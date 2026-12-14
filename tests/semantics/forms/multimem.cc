// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_90+
// with multicast objects, which the test GPU does not support).
#include "families.hh"

#include <cstddef>
#include <initializer_list>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// Keep results live through dispatch: libcu++ integer loads use non-volatile
		// asm, so the compiler can remove unused loads.
		struct element
		{
			std::string_view name;
			unsigned bits{};
			bool fp8{};
		};

		constexpr element b32{ "b32", 32 }, b64{ "b64", 64 }, u32{ "u32", 32 },
		    u64{ "u64", 64 }, s32{ "s32", 32 }, s64{ "s64", 64 }, f16{ "f16", 16 },
		    f16x2{ "f16x2", 32 }, bf16{ "bf16", 16 }, bf16x2{ "bf16x2", 32 },
		    f32{ "f32", 32 }, f64{ "f64", 64 }, e5m2{ "e5m2", 8, true },
		    e5m2x2{ "e5m2x2", 16, true }, e5m2x4{ "e5m2x4", 32, true },
		    e4m3{ "e4m3", 8, true }, e4m3x2{ "e4m3x2", 16, true },
		    e4m3x4{ "e4m3x4", 32, true };

		struct float_vector
		{
			unsigned count{};
			std::vector<element> elements;
		};

		const std::vector<float_vector>& float_vectors()
		{
			static const std::vector<float_vector> table{
			    { 1, { f16x2, bf16x2, f32, f64, e5m2x4, e4m3x4 } },
			    { 2,
			        { f16, f16x2, bf16, bf16x2, f32, e5m2x2, e5m2x4, e4m3x2, e4m3x4 } },
			    { 4,
			        { f16, f16x2, bf16, bf16x2, f32, e5m2, e5m2x2, e5m2x4, e4m3, e4m3x2,
			            e4m3x4 } },
			    { 8, { f16, bf16, e5m2, e4m3, e5m2x2, e4m3x2 } } };
			return table;
		}

		const std::vector<std::pair<std::string_view, element>>& integer_reductions()
		{
			static const std::vector<std::pair<std::string_view, element>> table{
			    { "add", u32 }, { "add", u64 }, { "add", s32 }, { "and", b32 },
			    { "and", b64 }, { "or", b32 }, { "or", b64 }, { "xor", b32 },
			    { "xor", b64 }, { "min", u32 }, { "min", s32 }, { "min", u64 },
			    { "min", s64 }, { "max", u32 }, { "max", s32 }, { "max", u64 },
			    { "max", s64 } };
			return table;
		}

		struct target
		{
			unsigned number{};
			char variant{};
		};

		form doc_form( std::string spelling, std::string operands, target where )
		{
			form item;
			item.instruction = spelling + " " + operands + ";";
			item.spelling = std::move( spelling );
			item.type = make_scalar( 'u', 32 );
			item.destination_bits = 32;
			item.target = where.number;
			item.target_variant = where.variant;
			item.doc_derived = true;
			return item;
		}

		std::vector<std::string> orderings(
		    std::initializer_list<std::string_view> orders, bool weak )
		{
			std::vector<std::string> result{ "" };
			if ( weak )
			{
				result.emplace_back( ".weak" );
			}
			for ( const auto order : orders )
			{
				for ( const auto scope : { ".cta", ".cluster", ".gpu", ".sys" } )
				{
					result.push_back(
					    std::string( "." ) + std::string( order ) + scope );
				}
			}
			return result;
		}

		form access( std::string_view operation, std::string_view prefix, bool global,
		    std::string_view qualifiers, const element& type, unsigned count, target where )
		{
			std::string spelling = "multimem.";
			spelling += operation;
			spelling += prefix;
			spelling += global ? ".global" : "";
			spelling += qualifiers;
			spelling += count > 1 ? ".v" + std::to_string( count ) : "";
			spelling += ".";
			spelling += type.name;
			const std::string address = global ? "[%global+16]" : "[%out]";
			const bool load = operation == "ld_reduce";
			std::string operand = count > 1 ? "{" : "";
			for ( unsigned index = 0; index < count; ++index )
			{
				operand += index == 0 ? "%m" : ", %m";
				operand += std::to_string( index );
			}
			if ( count > 1 )
			{
				operand += '}';
			}
			auto item = doc_form( std::move( spelling ),
			    load ? operand + ", " + address : address + ", " + operand, where );
			item.declarations = "\t.reg .b" + std::to_string( type.bits ) + " %m<"
			    + std::to_string( count ) + ">;\n";
			item.body = [ global, load, count, bits = type.bits ](
			                const form& self, std::ostream& out )
			{
				if ( global )
				{
					out << "\tcvta.to.global.u64 %global, %out;\n";
				}
				if ( !load )
				{
					for ( unsigned index = 0; index < count; ++index )
					{
						out << "\tld.global.b" << bits << " %m" << index
						    << ", [%in+" << index * bits / 8 << "];\n";
					}
				}
				write_dispatch( out, self.instruction );
				out << "done:\n";
				if ( load )
				{
					for ( unsigned index = 0; index < count; ++index )
					{
						out << "\tst.global.b" << bits << " [%out+"
						    << index * bits / 8 << "], %m" << index
						    << ";\n";
					}
				}
			};
			return item;
		}

		struct combination
		{
			std::string qualifiers;
			element type;
			unsigned count{};
		};

		std::vector<combination> combinations( std::string_view operation )
		{
			std::vector<combination> result;
			const bool load = operation == "ld_reduce";
			const bool store = operation == "st";
			if ( store )
			{
				for ( const auto& type : { b32, b64, u32, u64, s32, s64 } )
				{
					result.push_back( { "", type, 1 } );
				}
			}
			else
			{
				for ( const auto& [ name, type ] : integer_reductions() )
				{
					result.push_back( { "." + std::string( name ), type, 1 } );
				}
			}
			for ( const auto op : { "min", "max", "add" } )
			{
				const std::string_view reduction( op );
				if ( store && reduction != "add" )
				{
					continue;
				}
				for ( const auto accumulator : { "", ".acc::f32", ".acc::f16" } )
				{
					const std::string_view precision( accumulator );
					for ( const auto& entry : float_vectors() )
					{
						for ( const auto& type : entry.elements )
						{
							const bool half = type.name == "f16"
							    || type.name == "f16x2"
							    || type.name == "bf16"
							    || type.name == "bf16x2";
							if ( !store && !load
							    && ( type.fp8 || reduction != "add"
							        || !precision.empty() ) )
							{
								continue;
							}
							if ( reduction != "add" && !half
							    && !type.fp8 )
							{
								continue;
							}
							if ( !precision.empty()
							    && ( store || reduction != "add"
							        || ( precision == ".acc::f32"
							                ? !half
							                : !type.fp8 ) ) )
							{
								continue;
							}
							result.push_back(
							    { store ? std::string()
							            : "." + std::string( reduction )
							                + std::string( precision ),
							        type, entry.count } );
						}
					}
				}
			}
			return result;
		}

		void add_accesses( std::vector<form>& result, std::string_view operation,
		    const std::vector<std::string>& prefixes )
		{
			for ( const auto& item : combinations( operation ) )
			{
				// FP8 (including all .acc::f16 forms) requires sm_100a at PTX
				// 8.6; the sm_100f family suffices from PTX 8.8 onwards.
				const target where
				    = item.type.fp8 ? target{ 100, 'f' } : target{ 90 };
				for ( const auto& prefix : prefixes )
				{
					for ( const bool global : { false, true } )
					{
						result.push_back( access( operation, prefix, global,
						    item.qualifiers, item.type, item.count,
						    where ) );
					}
				}
			}
		}

		// multimem.st.async / multimem.red.async: PTX 9.3, sm_100.
		void add_async( std::vector<form>& result )
		{
			constexpr element stores[]{ { "b8", 8 }, { "b16", 16 }, b32, b64,
			    { "u8", 8 }, { "u16", 16 }, u32, u64, { "s8", 8 }, { "s16", 16 }, s32,
			    s64, f32, f64 };
			for ( const auto scope : { ".gpu", ".sys" } )
			{
				for ( const bool global : { false, true } )
				{
					const auto prefix = std::string( ".release" ) + scope;
					for ( const auto& type : stores )
					{
						result.push_back( access( "st.async", prefix,
						    global, "", type, 1, { 100 } ) );
					}
					for ( const auto& type : { u32, s32, u64 } )
					{
						result.push_back( access( "red.async", prefix,
						    global, ".add", type, 1, { 100 } ) );
					}
				}
			}
		}

		// PTX ISA 9.7.10.28.4.4-5: 16-byte aligned shared source, b16 mask
		// only for .cp_mask, and a 32-bit size in [16, 256] in steps of 16.
		form bulk( std::string spelling, target where, bool masked, bool register_size )
		{
			std::string operands = "[%global], [multimem_smem], ";
			operands += register_size ? "%temp" : "256";
			if ( masked )
			{
				operands += ", %mh0";
			}
			auto item = doc_form( std::move( spelling ), std::move( operands ), where );
			item.declarations = "\t.shared .align 16 .b8 multimem_smem[256];\n";
			if ( masked )
			{
				item.declarations += "\t.reg .b16 %mh0;\n";
			}
			item.body = [ masked, register_size ]( const form& self, std::ostream& out )
			{
				out << "\tcvta.to.global.u64 %global, %out;\n";
				if ( masked )
				{
					out << "\tld.global.b16 %mh0, [%in];\n";
				}
				if ( register_size )
				{
					out << "\tand.b32 %temp, %mode, 240;\n"
					       "\tadd.u32 %temp, %temp, 16;\n";
				}
				write_dispatch( out, self.instruction );
				out << "done:\n";
			};
			return item;
		}

		void add_bulk( std::vector<form>& result )
		{
			for ( const auto& prefix : orderings( { "relaxed" }, true ) )
			{
				for ( const bool masked : { false, true } )
				{
					auto spelling = "multimem.cp.async.bulk" + prefix
					    + ".global.shared::cta.bulk_group"
					    + ( masked ? ".cp_mask" : "" )
					    + ( prefix.starts_with( ".relaxed" ) ? ".b128" : "" );
					target where{ masked ? 100u : 90u };
					if ( !prefix.empty() )
					{
						where = masked ? target{ 100, 'f' }
						               : target{ 90, 'a' };
					}
					result.push_back(
					    bulk( std::move( spelling ), where, masked, false ) );
				}
			}
			const std::vector<std::pair<std::string, element>> entries{ { "add", u32 },
			    { "add", s32 }, { "add", u64 }, { "add", f32 }, { "add", f64 },
			    { "add.noftz", f16 }, { "add.noftz", bf16 }, { "add.noftz", f32 },
			    { "min", u32 }, { "min", s32 }, { "min", u64 }, { "min", s64 },
			    { "min", f16 }, { "min", bf16 }, { "max", u32 }, { "max", s32 },
			    { "max", u64 }, { "max", s64 }, { "max", f16 }, { "max", bf16 },
			    { "inc", u32 }, { "dec", u32 }, { "and", b32 }, { "and", b64 },
			    { "or", b32 }, { "or", b64 }, { "xor", b32 }, { "xor", b64 } };
			std::size_t rotation = 0;
			for ( const auto& prefix : orderings( { "relaxed" }, false ) )
			{
				for ( const auto& [ operation, type ] : entries )
				{
					result.push_back( bulk( "multimem.cp.reduce.async.bulk"
					        + prefix + ".global.shared::cta.bulk_group."
					        + operation + "." + std::string( type.name ),
					    { 90 }, false, rotation++ % 3 == 0 ) );
				}
			}
		}
	}

	std::vector<form> multimem_forms()
	{
		std::vector<form> result;
		result.reserve( 20 * 133 + 20 * 38 + 18 * 33 + 68 + 12 + 140 );
		add_accesses( result, "ld_reduce", orderings( { "relaxed", "acquire" }, true ) );
		add_accesses( result, "st", orderings( { "relaxed", "release" }, true ) );
		add_accesses( result, "red", orderings( { "relaxed", "release" }, false ) );
		add_async( result );
		add_bulk( result );
		return result;
	}
}
