#include "families.hh"

#include <algorithm>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		struct allocation
		{
			unsigned bits;
			std::uint64_t size;
			unsigned alignment;
			bool immediate_size;
		};

		// Stack addresses are implementation-defined. Check both ends and the
		// max(immAlign, 8) alignment (PTX ISA 9.7.19.3), only alignment for size 0.
		// An all-ones pointer distinguishes a skipped allocation.
		void add_allocation( std::vector<form>& result, const allocation& value )
		{
			const auto suffix = value.bits == 64 ? "u64" : "u32";
			std::string operands = "%pointer, ";
			operands += value.immediate_size ? std::to_string( value.size ) : "%size";
			if ( value.alignment != 0 )
			{
				operands += ", " + std::to_string( value.alignment );
			}
			auto& item = result.emplace_back( make_form(
			    std::string( "alloca." ) + suffix, make_scalar( 'b', 64 ), operands ) );
			item.instruction = "alloca." + std::string( suffix ) + " " + operands + ";";
			item.declarations = "\t.reg .b" + std::to_string( value.bits )
			    + " %pointer, %size;\n\t.reg .b64 %first, %last, %residue;\n"
			      "\t.reg .pred %skipped;\n";
			item.boundaries = standard_boundaries( 64 );
			const auto check = std::max( value.alignment, 8u );
			item.body = [ value, check ]( const form& probe, std::ostream& out )
			{
				const auto bits = std::to_string( value.bits );
				out << "\tmov.b" << bits << " %pointer, -1;\n";
				// Register sizes add (c & 8) so NVCC cannot fold the allocation into the
				// frame; the probe only touches the first `size` bytes.
				if ( value.bits == 64 )
				{
					out << "\tand.b64 %size, %raw_c, 8;\n";
				}
				else
				{
					out << "\tcvt.u32.u64 %size, %raw_c;\n\tand.b32 %size, "
					       "%size, 8;\n";
				}
				out << "\tadd.u" << bits << " %size, %size, " << value.size
				    << ";\n";
				write_dispatch( out, probe.instruction );
				out << "done:\n\tsetp.eq.b" << bits << " %skipped, %pointer, -1;\n"
				    << "\t@%skipped bra skipped;\n";
				if ( value.size == 0 )
				{
					out << "\tmov.b64 %d, 0;\n";
				}
				else
				{
					out << "\tst.local.u64 [%pointer], %raw_a;\n\tst.local.u64 "
					       "[%pointer+"
					    << value.size - 8
					    << "], %raw_b;\n\tld.local.u64 %first, [%pointer];\n"
					    << "\tld.local.u64 %last, [%pointer+" << value.size - 8
					    << "];\n"
					    << "\tmul.lo.u64 %d, %first, 3;\n\tadd.u64 %d, %d, "
					       "%last;\n";
				}
				if ( value.bits == 64 )
				{
					out << "\tand.b64 %residue, %pointer, " << check - 1
					    << ";\n";
				}
				else
				{
					out << "\tcvt.u64.u32 %residue, %pointer;\n\tand.b64 "
					       "%residue, %residue, "
					    << check - 1 << ";\n";
				}
				out << "\tadd.u64 %d, %d, %residue;\nskipped:\n";
				write_value( out, probe );
				out << "\tst.global.u64 [%out], %value;\n";
			};
			const auto size = value.size;
			item.reference = lane_reference(
			    [ size ](
			        const form&, const input& values, std::size_t ) -> std::uint64_t
			    {
				    if ( size == 0 )
				    {
					    return 0;
				    }
				    const auto first = size == 8 ? values.b : values.a;
				    return first * 3 + values.b;
			    } );
		}

		// Bit 0 checks that the restored stack pointer matches the original; bit 1
		// checks the allocation. Skipping the second save or the restore leaves a
		// sentinel or lowered pointer, so inactive threads report 2.
		// Select the readback with c to prevent NVCC from forwarding the stores
		// and deleting the alloca, which would leave the stack pointer unchanged.
		void add_stack_pointer( std::vector<form>& result, unsigned bits, bool restore )
		{
			const auto type = ".u" + std::to_string( bits );
			const auto spelling = ( restore ? "stackrestore" : "stacksave" ) + type;
			auto& item = result.emplace_back( make_form(
			    spelling, make_scalar( 'b', 64 ), restore ? "%target" : "%after" ) );
			item.declarations = "\t.reg .b" + std::to_string( bits )
			    + " %saved, %after, %pointer, %size, %lowered, %target, %address;\n"
			      "\t.reg .b64 %loaded, %expected;\n\t.reg .pred %same, %high;\n";
			item.body = [ bits, restore, type ]( const form& probe, std::ostream& out )
			{
				const auto width = std::to_string( bits );
				out << "\tmov.b" << width << " %after, -1;\n";
				if ( bits == 64 )
				{
					out << "\tand.b64 %size, %raw_c, 8;\n";
				}
				else
				{
					out << "\tcvt.u32.u64 %size, %raw_c;\n\tand.b32 %size, "
					       "%size, 8;\n";
				}
				out << "\tadd.u" << width << " %size, %size, 24;\n"
				    << "\tstacksave" << type << " %saved;\n"
				    << "\talloca" << type << " %pointer, %size, 16;\n"
				    << "\tst.local.u64 [%pointer], %raw_a;\n\tst.local.u64 "
				       "[%pointer+8], %raw_b;\n"
				    << "\tsub.u" << width << " %address, %size, 24;\n\tadd.u"
				    << width
				    << " %address, %pointer, %address;\n\tld.local.u64 %loaded, "
				       "[%address];\n"
				    << "\tand.b64 %expected, %raw_c, 8;\n\tsetp.ne.b64 %high, "
				       "%expected, 0;\n"
				    << "\tselp.b64 %expected, %raw_b, %raw_a, %high;\n";
				if ( !restore )
				{
					out << "\tstackrestore" << type << " %saved;\n";
				}
				if ( restore )
				{
					// ptxas restores the stack pointer even when a guard is false, and NVCC
					// turns a branch around it into a guard, so every mode restores: inactive
					// threads restore the pointer saved after the allocation.
					out << "\tstacksave" << type << " %lowered;\n\tmov.b"
					    << width << " %target, %saved;\n"
					    << "\tsetp.eq.u32 %dispatch, %mode, 1;\n\t@%dispatch "
					       "selp.b"
					    << width << " %target, %saved, %lowered, %guard;\n"
					    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n\t@%dispatch "
					       "selp.b"
					    << width << " %target, %lowered, %saved, %guard;\n"
					    << "\tstackrestore" << type << " %target;\n\tstacksave"
					    << type << " %after;\n";
				}
				else
				{
					write_dispatch( out, probe.instruction );
				}
				out << "done:\n\tsetp.eq.b" << width << " %same, %after, %saved;\n"
				    << "\tselp.b64 %d, 1, 0, %same;\n\tsetp.eq.b64 %same, %loaded, "
				       "%expected;\n"
				    << "\t@%same add.u64 %d, %d, 2;\n";
				write_value( out, probe );
				out << "\tst.global.u64 [%out], %value;\n";
			};
			item.boundaries = standard_boundaries( 64 );
			item.reference
			    = []( const form&, std::span<const input> inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{ return is_active( inputs[ thread ], guard_mode ) ? 3 : 2; };
		}
	}

	std::vector<form> stack_forms()
	{
		std::vector<form> result;
		for ( const unsigned bits : { 64u, 32u } )
		{
			for ( const bool immediate : { false, true } )
			{
				for ( const unsigned alignment :
				    { 0u, 1u, 8u, 16u, 32u, 64u, 256u } )
				{
					add_allocation(
					    result, { bits, 24, alignment, immediate } );
				}
				// 512 bytes stays well within the 1 KiB default per-thread stack.
				for ( const std::uint64_t size : { 0ull, 8ull, 512ull } )
				{
					add_allocation( result, { bits, size, 16, immediate } );
				}
			}
			for ( const bool restore : { false, true } )
			{
				add_stack_pointer( result, bits, restore );
			}
		}
		return result;
	}
}
