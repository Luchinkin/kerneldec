#include "families.hh"

#include <ostream>
#include <string>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		constexpr std::string_view shared_variables
		    = "\t.shared .align 16 .b8 response[16];\n\t.shared .align 8 .b64 barrier;\n"
		      "\t.reg .b64 %response, %barrier;\n\t.reg .b128 %q;\n"
		      "\t.reg .b32 %v<3>, %s<3>, %extra<2>, %limit, %status;\n"
		      "\t.reg .pred %ready, %success, %skip;\n";

		constexpr std::string_view cluster_sync
		    = "\tbarrier.cluster.arrive;\n\tbarrier.cluster.wait;\n";

		// PTX ISA 9.7.15.18-19. Each CTA has one thread. Each cluster makes at
		// most one request, so no CTA retries after a failed cancellation.
		void cancellation_body( const form& item, std::ostream& out )
		{
			const bool multicast = item.cluster[ 0 ] != 0;
			const bool request = item.cancellation == cancellation_probe::request;
			out << "\tld.param.u64 %raw_guard, [payload];\n"
			       "\tsetp.ne.u64 %guard, %raw_guard, 0;\n"
			       "\tmov.u32 %index, %ctaid.z;\n\tmov.u32 %temp, %nctaid.y;\n"
			       "\tmul.lo.u32 %index, %index, %temp;\n\tmov.u32 %temp, %ctaid.y;\n"
			       "\tadd.u32 %index, %index, %temp;\n\tmov.u32 %temp, %nctaid.x;\n"
			       "\tmul.lo.u32 %index, %index, %temp;\n\tmov.u32 %temp, %ctaid.x;\n"
			       "\tadd.u32 %index, %index, %temp;\n\tmul.wide.u32 %offset, %index, "
			       "40;\n"
			       "\tadd.u64 %out, %out, %offset;\n"
			       "\tmov.u64 %response, response;\n\tcvta.shared.u64 %response, "
			       "%response;\n"
			       "\tmov.u64 %barrier, barrier;\n\tcvta.shared.u64 %barrier, "
			       "%barrier;\n"
			       "\tmbarrier.init.shared::cta.b64 [barrier], 1;\n"
			       "\tmbarrier.arrive.expect_tx.release.cluster.shared::cta.b64 _, "
			       "[barrier], 16;\n";
			if ( multicast )
			{
				out << cluster_sync
				    << "\tmov.u32 %temp, %cluster_ctarank;\n"
				       "\tsetp.ne.u32 %condition, %temp, 0;\n"
				       "\t@%condition bra done;\n";
			}
			if ( request )
			{
				write_dispatch( out, item.instruction );
				out << "done:\n"
				       "\tmov.u32 %status, 0;\n"
				       "\tsetp.eq.u32 %skip, %mode, 1;\n"
				       "\tnot.pred %condition, %guard;\n"
				       "\tand.pred %skip, %skip, %condition;\n"
				       "\t@%skip bra finish;\n"
				       "\tsetp.eq.u32 %skip, %mode, 2;\n"
				       "\tand.pred %skip, %skip, %guard;\n"
				       "\t@%skip bra finish;\n";
			}
			else
			{
				out << "\tclusterlaunchcontrol.try_cancel.async.shared::cta."
				       "mbarrier::complete_tx::bytes.b128 [response], [barrier];\n";
			}

			// A missing request or a missing multicast delivery must report a
			// timeout, not park the grid forever or inspect an unwritten response.
			out << "\tmov.u32 %limit, 65536;\n\tmov.u32 %status, 3;\n"
			       "poll:\n\tmbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 "
			       "%ready, [barrier], 0;\n\t@%ready bra received;\n"
			       "\tsub.u32 %limit, %limit, 1;\n\tsetp.ne.u32 %condition, %limit, "
			       "0;\n"
			       "\t@%condition bra poll;\n\tbra finish;\n"
			       "received:\n\tld.shared.b128 %q, [response];\n"
			       "\tclusterlaunchcontrol.query_cancel.is_canceled.pred.b128 "
			       "%success, %q;\n"
			       "\tselp.u32 %status, 2, 1, %success;\n";
			if ( item.cancellation == cancellation_probe::is_canceled )
			{
				out << "\tmov.pred %d, 0;\n";
				write_dispatch( out, item.instruction );
				out << "done:\n\tselp.u32 %temp, 1, 0, %d;\n"
				       "\tst.global.u32 [%out+28], %temp;\n";
			}
			out << "\t@!%success bra finish;\n"
			       "\tclusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 "
			       "{%v0, %v1, %v2, _}, %q;\n";
			for ( unsigned i = 0; i < 3; ++i )
			{
				out << "\tclusterlaunchcontrol.query_cancel.get_first_ctaid::"
				    << "xyz"[ i ] << ".b32.b128 %s" << i << ", %q;\n"
				    << "\tst.global.u32 [%out+" << 4 + i * 4 << "], %v" << i
				    << ";\n"
				    << "\tst.global.u32 [%out+" << 16 + i * 4 << "], %s" << i
				    << ";\n";
			}
			if ( !request && item.cancellation != cancellation_probe::is_canceled )
			{
				out << "\tmov.u32 %d, 0xffffffff;\n"
				       "\tmov.u32 %extra0, 0xffffffff;\n\tmov.u32 %extra1, "
				       "0xffffffff;\n";
				write_dispatch( out, item.instruction );
				out << "done:\n\tst.global.u32 [%out+28], %d;\n";
				if ( item.cancellation == cancellation_probe::vector )
				{
					out << "\tst.global.u32 [%out+32], %extra0;\n"
					       "\tst.global.u32 [%out+36], %extra1;\n";
				}
			}
			out << "finish:\n";
			if ( multicast )
			{
				out << cluster_sync;
			}
			out << "\tst.global.u32 [%out], %status;\n";
		}
	}

	std::vector<form> launch_control_forms()
	{
		std::vector<form> result;
		const auto add = [ & ]( std::string spelling, std::string operands, char variant,
		                     cancellation_probe kind )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( spelling ), make_scalar( 'b', 32 ), operands,
			        kind == cancellation_probe::is_canceled ? 1 : 32 ) );
			item.target = variant == 0 ? 100 : 120;
			item.target_variant = variant;
			if ( variant != 0 )
			{
				item.cluster = { 2, 1, 1 };
			}
			item.cancellation = kind;
			item.declarations = std::string( shared_variables );
			item.body = cancellation_body;
		};
		const std::string generic_request
		    = "clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes";
		const std::string shared_request = "clusterlaunchcontrol.try_cancel.async.shared::"
		                                   "cta.mbarrier::complete_tx::bytes";
		using enum cancellation_probe;
		add( generic_request + ".b128", "[%response], [%barrier]", 0, request );
		add( shared_request + ".b128", "[response], [barrier]", 0, request );
		add( generic_request + ".multicast::cluster::all.b128", "[%response], [%barrier]",
		    'a', request );
		add( shared_request + ".multicast::cluster::all.b128", "[response], [barrier]", 'a',
		    request );
		add( "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128", "%d, %q", 0,
		    is_canceled );
		add( "clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128",
		    "{%d, %extra0, %extra1, _}, %q", 0, vector );
		constexpr cancellation_probe kinds[]{ x, y, z };
		for ( unsigned i = 0; i < 3; ++i )
		{
			add( std::string( "clusterlaunchcontrol.query_cancel.get_first_ctaid::" )
			        + "xyz"[ i ] + ".b32.b128",
			    "%d, %q", 0, kinds[ i ] );
		}
		return result;
	}
}
