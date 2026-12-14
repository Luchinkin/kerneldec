// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_107f).
#include "families.hh"

#include <string>
#include <vector>

namespace kerneldec::semantics
{
	// trace.mark has no observable result; the forms are compile-only.
	std::vector<form> trace_forms()
	{
		std::vector<form> result;
		const auto add = [ & ]( std::string spelling, unsigned bits, std::string operands )
		{
			auto& item = result.emplace_back( make_form(
			    std::move( spelling ), make_scalar( 'b', bits ), operands ) );
			item.target = 107;
			item.target_variant = 'f';
			item.doc_derived = true;
		};
		add( "trace.mark", 32, "1" );
		add( "trace.mark.b32", 32, "2, %a" );
		add( "trace.mark.b64", 64, "3, %a" );
		add( "trace.mark.cond", 32, "4, %condition" );
		add( "trace.mark.cond.b32", 32, "5, !%condition, %a" );
		add( "trace.mark.cond.b64", 64, "4095, %condition, %a" );
		return result;
	}
}
