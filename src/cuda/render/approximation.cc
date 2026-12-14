#include "nodes.hh"

#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		struct approximation_spelling
		{
			std::string_view instruction;
			std::string_view constraint;
			ir::width type{};
		};

		approximation_spelling spelling( ir::approximation_kind kind )
		{
			switch ( kind )
			{
			case ir::approximation_kind::reciprocal_f64:
				return { "rcp.approx.ftz.f64", "l", ir::width::b64 };
			case ir::approximation_kind::reciprocal_square_root_f64:
				return { "rsqrt.approx.ftz.f64", "l", ir::width::b64 };
			case ir::approximation_kind::square_root_f32:
				return { "sqrt.approx.f32", "r", ir::width::b32 };
			case ir::approximation_kind::square_root_ftz_f32:
				return { "sqrt.approx.ftz.f32", "r", ir::width::b32 };
			case ir::approximation_kind::exponential_f16:
				return { "ex2.approx.f16", "h", ir::width::b16 };
			case ir::approximation_kind::exponential_f16x2:
				return { "ex2.approx.f16x2", "r", ir::width::b32 };
			case ir::approximation_kind::exponential_ftz_bf16:
				return { "ex2.approx.ftz.bf16", "h", ir::width::b16 };
			case ir::approximation_kind::exponential_ftz_bf16x2:
				return { "ex2.approx.ftz.bf16x2", "r", ir::width::b32 };
			}
			std::unreachable();
		}
	}

	// hexp2/h2exp2, sqrtf and double rcp/rsqrt round differently from these
	// PTX approximations.
	void emit( context& renderer, const ir::hardware_approximation& operation )
	{
		const auto [ instruction, constraint, type ] = spelling( operation.kind );
		auto& output = renderer.output();
		output += "asm(\"";
		output += instruction;
		output += " %0, %1;\" : \"=";
		output += constraint;
		output += "\"(";
		renderer.name( 'r', operation.destination.index );
		output += ") : \"";
		output += constraint;
		output += "\"(";
		renderer.cast( operation.source, type );
		output += "))";
	}
}
