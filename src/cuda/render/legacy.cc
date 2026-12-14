#include "nodes.hh"

#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string_view shuffle_spelling( ir::legacy_shuffle_mode mode )
		{
			switch ( mode )
			{
			case ir::legacy_shuffle_mode::up:
				return "shfl.up.b32";
			case ir::legacy_shuffle_mode::down:
				return "shfl.down.b32";
			case ir::legacy_shuffle_mode::butterfly:
				return "shfl.bfly.b32";
			case ir::legacy_shuffle_mode::index:
				return "shfl.idx.b32";
			}
			std::unreachable();
		}

		std::string_view vote_spelling( ir::legacy_vote_mode mode )
		{
			switch ( mode )
			{
			case ir::legacy_vote_mode::all:
				return "vote.all.pred";
			case ir::legacy_vote_mode::any:
				return "vote.any.pred";
			case ir::legacy_vote_mode::uniform:
				return "vote.uni.pred";
			case ir::legacy_vote_mode::ballot:
				return "vote.ballot.b32";
			}
			std::unreachable();
		}

		void input( context& renderer, ir::expression_id value )
		{
			auto& output = renderer.output();
			output += "\"r\"(";
			renderer.cast( value, ir::width::b32 );
			output += ')';
		}
	}

	// Legacy shfl and vote lack .sync. Like the input, the generated source
	// needs a toolchain that can target architectures below sm_70.
	void emit( context& renderer, const ir::legacy_shuffle& operation )
	{
		auto& output = renderer.output();
		const auto instruction = shuffle_spelling( operation.mode );
		if ( !operation.in_range )
		{
			output += "asm volatile(\"";
			output += instruction;
			output += " %0, %1, %2, %3;\" : \"=r\"(";
			renderer.name( 'r', operation.destination.index );
			output += ") : ";
		}
		else
		{
			output += "{ std::uint32_t ";
			output += renderer.prefix();
			output += "in_range; asm volatile(\"{ .reg .pred kd_p; ";
			output += instruction;
			output += " %0|kd_p, %2, %3, %4; selp.u32 %1, 1, 0, kd_p; }\" : \"=r\"(";
			renderer.name( 'r', operation.destination.index );
			output += "), \"=r\"(";
			output += renderer.prefix();
			output += "in_range) : ";
		}
		input( renderer, operation.value );
		output += ", ";
		input( renderer, operation.lane );
		output += ", ";
		input( renderer, operation.clamp );
		output += ')';
		if ( operation.in_range )
		{
			output += "; ";
			renderer.name( 'r', operation.in_range->index );
			output += " = ";
			output += renderer.prefix();
			output += "in_range != 0; }";
		}
	}

	void emit( context& renderer, const ir::legacy_vote& operation )
	{
		auto& output = renderer.output();
		const bool ballot = operation.mode == ir::legacy_vote_mode::ballot;
		if ( !ballot )
		{
			output += "{ std::uint32_t ";
			output += renderer.prefix();
			output += "voted; ";
		}
		output += ballot
		    ? "asm volatile(\"{ .reg .pred kd_p; setp.ne.u32 kd_p, %1, 0; "
		    : "asm volatile(\"{ .reg .pred kd_p, kd_d; setp.ne.u32 kd_p, %1, 0; ";
		output += vote_spelling( operation.mode );
		output += ballot ? " %0, " : " kd_d, ";
		output += operation.negated ? "!kd_p; " : "kd_p; ";
		if ( !ballot )
		{
			output += "selp.u32 %0, 1, 0, kd_d; ";
		}
		output += "}\" : \"=r\"(";
		if ( ballot )
		{
			renderer.name( 'r', operation.destination.index );
		}
		else
		{
			output += renderer.prefix();
			output += "voted";
		}
		output += ") : ";
		input( renderer, operation.predicate );
		output += ')';
		if ( !ballot )
		{
			output += "; ";
			renderer.name( 'r', operation.destination.index );
			output += " = ";
			output += renderer.prefix();
			output += "voted != 0; }";
		}
	}
}
