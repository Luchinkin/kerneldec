// Multicast arrivals: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
#include "mbarrier.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	const std::string_view lane_declarations
	    = "\t.shared .align 16 .b8 copy_window[512];\n"
	      "\t.shared .align 8 .b8 barrier_window[256];\n"
	      "\t.reg .b32 %slot, %bar, %lane, %count, %pending, %spins, %size, %parity;\n"
	      "\t.reg .b64 %slot_wide, %bar_wide, %bar_generic, %state, %probe, %low, %high, "
	      "%scratch;\n"
	      "\t.reg .pred %active, %waited, %early, %late, %leader, %spinning;\n";

	void write_lane_setup( std::ostream& out )
	{
		out << "\tand.b32 %lane, %index, 31;\n\tshl.b32 %temp, %lane, 4;\n"
		    << "\tmov.u32 %slot, copy_window;\n\tadd.u32 %slot, %slot, %temp;\n"
		    << "\tmov.u64 %slot_wide, copy_window;\n\tcvt.u64.u32 %offset, %temp;\n"
		    << "\tadd.u64 %slot_wide, %slot_wide, %offset;\n\tshl.b32 %temp, %lane, 3;\n"
		    << "\tmov.u32 %bar, barrier_window;\n\tadd.u32 %bar, %bar, %temp;\n"
		    << "\tmov.u64 %bar_wide, barrier_window;\n\tcvt.u64.u32 %offset, %temp;\n"
		    << "\tadd.u64 %bar_wide, %bar_wide, %offset;\n"
		    << "\tcvta.shared.u64 %bar_generic, %bar_wide;\n"
		    << "\tmov.u32 %temp, 1;\n\tsetp.eq.u32 %dispatch, %mode, 1;\n"
		    << "\t@%dispatch selp.u32 %temp, 1, 0, %guard;\n"
		    << "\tsetp.eq.u32 %dispatch, %mode, 2;\n"
		    << "\t@%dispatch selp.u32 %temp, 0, 1, %guard;\n"
		    << "\tsetp.ne.u32 %active, %temp, 0;\n\tmov.pred %early, 0;\n"
		    << "\tmov.pred %late, 0;\n\tmov.pred %waited, 0;\n";
	}

	std::string_view barrier_operand( std::string_view space )
	{
		if ( space.empty() )
		{
			return "%bar_generic";
		}
		return space == ".shared" ? "%bar" : "%bar_wide";
	}

	void write_spin( std::ostream& out, std::string_view state, std::string_view label )
	{
		out << "\tmov.u32 %spins, 0;\n"
		    << label << ":\n\tmbarrier.test_wait.shared.b64 %waited, [%bar], " << state
		    << ";\n\t@%waited bra " << label << "_done;\n\tadd.u32 %spins, %spins, 1;\n"
		    << "\tsetp.lt.u32 %spinning, %spins, 1048576;\n\t@%spinning bra " << label
		    << ";\n"
		    << label << "_done:\n";
	}

	void write_flag( std::ostream& out, std::string_view flag, unsigned shift )
	{
		out << "\tselp.u64 %scratch, 1, 0, " << flag << ";\n\tshl.b64 %scratch, %scratch, "
		    << shift << ";\n\tor.b64 %value, %value, %scratch;\n";
	}

	std::vector<input> lane_inputs()
	{
		constexpr std::array<std::uint32_t, thread_count / 32> guards{ 0xffffffffu,
		    0x00000000u, 0x0000ffffu, 0xaaaaaaaau, 0x55555555u, 0x80000001u, 0x7ffffffeu,
		    0x12345678u, 0xedcba987u, 0x00000001u, 0x0f0f0f0fu, 0xfffffff0u };
		const auto hash = []( std::uint64_t value )
		{
			value = ( value + 1 ) * 0x9e3779b97f4a7c15ull;
			value ^= value >> 29;
			value *= 0xbf58476d1ce4e5b9ull;
			return value ^ ( value >> 32 );
		};
		std::vector<input> result;
		result.reserve( thread_count );
		for ( std::size_t thread = 0; thread < thread_count; ++thread )
		{
			result.push_back( { hash( thread ), hash( thread + thread_count ),
			    hash( thread + 2 * thread_count ),
			    ( guards[ thread / 32 ] >> ( thread % 32 ) ) & 1u } );
		}
		return result;
	}

	namespace
	{
		// Each lane uses its own CTA's barrier, even in the cluster window.
		constexpr std::array<std::string_view, 4> order_spaces{
		    "", ".shared", ".shared::cta", ".shared::cluster" };
		constexpr auto spaces = std::span{ order_spaces }.first<3>();
		constexpr std::uint64_t large_count = 1000;
		constexpr std::array<std::string_view, 4> release_orders{
		    ".release.cta", ".release.cluster", ".relaxed.cta", ".relaxed.cluster" };
		constexpr std::array<std::string_view, 4> acquire_orders{
		    ".acquire.cta", ".acquire.cluster", ".relaxed.cta", ".relaxed.cluster" };

		// PTX ISA 9.7.15.16: `.release.cta`/`.acquire.cta` need sm_80, `.cluster` scope and
		// `.relaxed` sm_90.
		unsigned order_target( std::string_view order )
		{
			return order.empty() || order.ends_with( "e.cta" ) ? 80 : 90;
		}

		using lane_compute
		    = std::uint64_t ( * )( const form& item, const input& values, bool active );

		// Lane-private probes: unlike lane_reference, inactive lanes still report.
		reference_function active_reference( lane_compute compute )
		{
			return [ compute ]( const form& item, std::span<const input> launch_inputs,
			           std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				return compute( item, values, is_active( values, guard_mode ) )
				    & mask( item.destination_bits );
			};
		}

		body_generator barrier_body( std::string setup, std::string epilogue )
		{
			return [ setup = std::move( setup ), epilogue = std::move( epilogue ) ](
			           const form& item, std::ostream& out )
			{
				write_lane_setup( out );
				out << setup;
				write_dispatch( out, item.instruction );
				out << "done:\n" << epilogue << "\tst.global.u64 [%out], %value;\n";
			};
		}

		form& add_form( std::vector<form>& result, std::string spelling,
		    std::string_view operands, unsigned destination_bits, std::string setup,
		    std::string epilogue, lane_compute compute )
		{
			auto& item = result.emplace_back( make_form( std::move( spelling ),
			    make_scalar( 'u', 64 ), operands, destination_bits ) );
			item.declarations = std::string( lane_declarations );
			item.boundaries = lane_inputs();
			item.body = barrier_body( std::move( setup ), std::move( epilogue ) );
			item.reference = active_reference( compute );
			return item;
		}

		constexpr std::string_view read_pending
		    = "\tmbarrier.arrive.noComplete.shared.b64 %probe, [%bar], 1;\n"
		      "\tmbarrier.pending_count.b64 %pending, %probe;\n";

		std::uint64_t register_count( const input& values )
		{
			return ( values.a & 0x7ffff ) + 2;
		}

		std::uint64_t arrival_count( const input& values )
		{
			return ( values.b & 0xff ) + 1;
		}

		bool has_state( const form& item )
		{
			return item.instruction.find( " _," ) == std::string::npos;
		}

		void init_forms( std::vector<form>& result )
		{
			constexpr std::string_view register_setup
			    = "\tcvt.u32.u64 %count, %raw_a;\n\tand.b32 %count, %count, 524287;\n"
			      "\tadd.u32 %count, %count, 2;\n";
			const std::string epilogue
			    = "\t@!%active mbarrier.init.shared.b64 [%bar], 5;\n"
			    + std::string( read_pending )
			    + "\tmbarrier.inval.shared.b64 [%bar];\n\tcvt.u64.u32 %value, "
			      "%pending;\n";
			constexpr std::array<std::string_view, 3> immediates{ "2", "1048575", "2" };
			for ( std::size_t space = 0; space < spaces.size(); ++space )
			{
				const auto spelling
				    = "mbarrier.init" + std::string( spaces[ space ] ) + ".b64";
				const auto address = "["
				    + std::string( barrier_operand( spaces[ space ] ) ) + "], ";
				add_form( result, spelling, address + "%count", 64,
				    std::string( register_setup ), epilogue,
				    []( const form&, const input& values,
				        bool active ) -> std::uint64_t
				    { return active ? register_count( values ) : 5; } );
				add_form( result, spelling,
				    address + std::string( immediates[ space ] ), 64, {}, epilogue,
				    []( const form& item, const input&,
				        bool active ) -> std::uint64_t
				    {
					    if ( !active )
					    {
						    return 5;
					    }
					    return item.instruction.find( "1048575" )
					            != std::string::npos
					        ? 1048575
					        : 2;
				    } );
			}
		}

		void invalidate_forms( std::vector<form>& result )
		{
			const std::string epilogue
			    = "\t@!%active mbarrier.inval.shared.b64 [%bar];\n"
			      "\tmbarrier.init.shared.b64 [%bar], 7;\n"
			    + std::string( read_pending )
			    + "\tmbarrier.inval.shared.b64 [%bar];\n\tcvt.u64.u32 %value, "
			      "%pending;\n";
			for ( const auto space : spaces )
			{
				add_form( result, "mbarrier.inval" + std::string( space ) + ".b64",
				    "[" + std::string( barrier_operand( space ) ) + "]", 64,
				    "\tmbarrier.init.shared.b64 [%bar], 3;\n", epilogue,
				    []( const form&, const input&, bool ) -> std::uint64_t
				    { return 7; } );
			}
		}

		// Both arrivals decrement the pending count; only arrive_drop lowers
		// the next phase's expected count.
		void arrive_forms( std::vector<form>& result, std::string_view order )
		{
			for ( const bool drop : { false, true } )
			{
				for ( const auto space : order_spaces )
				{
					for ( const bool sink : { false, true } )
					{
						if ( !sink && space == ".shared::cluster" )
						{
							continue;
						}
						std::string epilogue = std::string( read_pending )
						    + "\tcvt.u64.u32 %value, %pending;\n";
						if ( !sink )
						{
							epilogue += "\t@%active "
							            "mbarrier.test_wait.shared.b64 "
							            "%early, "
							            "[%bar], %state;\n";
						}
						epilogue += "\t@!%active "
						            "mbarrier.arrive.shared.b64 %scratch, "
						            "[%bar];\n"
						            "\tmbarrier.arrive.shared.b64 "
						            "%scratch, [%bar];\n"
						            "\tmbarrier.arrive.shared.b64 "
						            "%scratch, [%bar];\n";
						std::ostringstream spin;
						write_spin( spin, "%scratch", "spin" );
						epilogue += spin.str();
						if ( !sink )
						{
							epilogue += "\t@%active "
							            "mbarrier.test_wait.shared.b64 "
							            "%late, "
							            "[%bar], %state;\n";
						}
						std::ostringstream flags;
						flags << read_pending
						      << "\tcvt.u64.u32 %probe, "
						         "%pending;\n\tshl.b64 %probe, %probe, "
						         "8;\n\tor.b64 %value, %value, %probe;\n";
						write_flag( flags, "%early", 16 );
						write_flag( flags, "%late", 17 );
						write_flag( flags, "%waited", 18 );
						epilogue += flags.str()
						    + "\tmbarrier.inval.shared.b64 [%bar];\n";
						const auto operands
						    = std::string( sink ? "_" : "%state" ) + ", ["
						    + std::string( barrier_operand( space ) ) + "]";
						add_form( result,
						    std::string( drop ? "mbarrier.arrive_drop"
						                      : "mbarrier.arrive" )
						        + std::string( order )
						        + std::string( space ) + ".b64",
						    operands, 64,
						    "\tmbarrier.init.shared.b64 [%bar], 4;\n",
						    epilogue,
						    []( const form& item, const input&,
						        bool active ) -> std::uint64_t
						    {
							    const bool drop = item.instruction.find(
							                          "arrive_drop" )
							        != std::string::npos;
							    const std::uint64_t first
							        = active ? 3 : 4;
							    const std::uint64_t next
							        = active && drop ? 3 : 4;
							    const bool late
							        = active && has_state( item );
							    return first | ( next << 8 )
							        | ( std::uint64_t{ late } << 17 )
							        | ( std::uint64_t{ 1 } << 18 );
						    } )
						    .target = space == ".shared::cluster"
						    ? 90
						    : order_target( order );
					}
				}
			}
		}

		// Compare the pending count recorded by the arrival with the count left
		// afterwards. The finishing arrive_drop also changes the next phase's count.
		void counted_arrive_forms(
		    std::vector<form>& result, std::string_view modifier, std::string_view order )
		{
			const auto space_count
			    = modifier.empty() ? order_spaces.size() : spaces.size();
			constexpr std::string_view count_setup
			    = "\tmbarrier.init.shared.b64 [%bar], 1000;\n\tcvt.u32.u64 %count, "
			      "%raw_b;\n"
			      "\tand.b32 %count, %count, 255;\n\tadd.u32 %count, %count, 1;\n"
			      "\tmov.u32 %size, 0;\n";
			for ( const bool drop : { false, true } )
			{
				for ( std::size_t space = 0; space < space_count; ++space )
				{
					for ( const bool sink : { false, true } )
					{
						if ( !sink
						    && order_spaces[ space ] == ".shared::cluster" )
						{
							continue;
						}
						const bool immediate
						    = ( space + ( sink ? 1 : 0 ) ) % 2 == 1;
						std::string epilogue = std::string( read_pending )
						    + "\tcvt.u64.u32 %value, %pending;\n";
						if ( drop )
						{
							std::ostringstream complete;
							complete
							    << "\tsub.u32 %size, %pending, 2;\n"
							    << "\tmbarrier.arrive.noComplete."
							       "shared.b64 %scratch, "
							       "[%bar], %size;\n"
							    << "\tmbarrier.arrive.shared.b64 "
							       "%scratch, [%bar];\n";
							write_spin( complete, "%scratch", "spin" );
							complete << "\tmov.u32 %size, 0;\n"
							         << read_pending
							         << "\tcvt.u64.u32 %probe, "
							            "%pending;\n\tshl.b64 %probe, "
							            "%probe, 16;\n\tor.b64 %value, "
							            "%value, %probe;\n";
							write_flag( complete, "%waited", 48 );
							epilogue += complete.str();
						}
						// Only .noComplete states support pending_count. For other
						// arrivals, check phase completion after arrive_drop.
						if ( !sink && !modifier.empty() )
						{
							epilogue += "\t@%active "
							            "mbarrier.pending_count.b64 "
							            "%size, %state;\n";
						}
						else if ( !sink )
						{
							epilogue
							    += "\t@%active "
							       "mbarrier.test_wait.shared.b64 "
							       "%late, [%bar], %state;\n"
							       "\tselp.u32 %size, 1, 0, %late;\n";
						}
						epilogue
						    += "\tcvt.u64.u32 %probe, %size;\n\tshl.b64 "
						       "%probe, %probe, "
						       "32;\n\tor.b64 %value, %value, %probe;\n"
						       "\tmbarrier.inval.shared.b64 [%bar];\n";
						const auto operands
						    = std::string( sink ? "_" : "%state" ) + ", ["
						    + std::string(
						        barrier_operand( order_spaces[ space ] ) )
						    + "], " + ( immediate ? "3" : "%count" );
						auto& item = add_form( result,
						    std::string( drop ? "mbarrier.arrive_drop"
						                      : "mbarrier.arrive" )
						        + std::string( modifier )
						        + std::string( order )
						        + std::string( order_spaces[ space ] )
						        + ".b64",
						    operands, 64, std::string( count_setup ),
						    epilogue,
						    []( const form& item, const input& values,
						        bool active ) -> std::uint64_t
						    {
							    const bool drop = item.instruction.find(
							                          "arrive_drop" )
							        != std::string::npos;
							    const bool immediate
							        = item.instruction.ends_with(
							            ", 3;" );
							    const auto count = immediate
							        ? 3
							        : arrival_count( values );
							    const auto pending = active
							        ? large_count - count
							        : large_count;
							    auto result = pending;
							    if ( drop )
							    {
								    result |= ( pending << 16 )
								        | ( std::uint64_t{ 1 }
								            << 48 );
							    }
							    const bool no_complete
							        = item.instruction.find(
							              ".noComplete" )
							        != std::string::npos;
							    if ( active && has_state( item ) )
							    {
								    result
								        |= ( no_complete
								                   ? large_count
								                   : std::
								                         uint64_t{ drop } )
								        << 32;
							    }
							    return result;
						    } );
						item.target
						    = modifier.empty() ? 90 : order_target( order );
					}
				}
			}
		}

		void test_wait_forms( std::vector<form>& result, std::string_view order )
		{
			const std::string epilogue = "\tselp.u64 %value, 1, 0, %d;\n" + [ & ]
			{
				std::ostringstream flags;
				write_flag( flags, "%early", 1 );
				return flags.str();
			}() + "\tmbarrier.inval.shared.b64 [%bar];\n";
			for ( const auto space : spaces )
			{
				add_form( result,
				    "mbarrier.test_wait" + std::string( order )
				        + std::string( space ) + ".b64",
				    "%d, [" + std::string( barrier_operand( space ) ) + "], %state",
				    1,
				    "\tmbarrier.init.shared.b64 [%bar], 2;\n"
				    "\tmbarrier.arrive.shared.b64 %state, [%bar];\n"
				    "\tmbarrier.test_wait.shared.b64 %early, [%bar], %state;\n"
				    "\tmbarrier.arrive.shared.b64 %scratch, [%bar];\n",
				    epilogue,
				    []( const form&, const input&, bool active ) -> std::uint64_t
				    { return active ? 1 : 0; } )
				    .target = order_target( order );
			}
		}

		// After phase 0 of a barrier of one completes, parity 0 names the completed phase
		// and parity 1 the current one; only the low bit of a register parity counts.
		void parity_forms( std::vector<form>& result, std::string_view order )
		{
			const std::string epilogue = "\tselp.u64 %value, 1, 0, %d;\n" + [ & ]
			{
				std::ostringstream flags;
				write_flag( flags, "%early", 1 );
				return flags.str();
			}() + "\tmbarrier.inval.shared.b64 [%bar];\n";
			constexpr std::string_view setup
			    = "\tmbarrier.init.shared.b64 [%bar], 1;\n\tcvt.u32.u64 %parity, "
			      "%raw_c;\n"
			      "\tmbarrier.test_wait.parity.shared.b64 %early, [%bar], 0;\n"
			      "\tmbarrier.arrive.shared.b64 %scratch, [%bar];\n";
			const auto compute = []( const form& item, const input& values,
			                         bool active ) -> std::uint64_t
			{
				const auto operand
				    = item.instruction.substr( item.instruction.rfind( ' ' ) + 1 );
				const auto parity = operand == "%parity;" ? values.c & 1
				    : operand == "1;"                     ? 1
				                                          : 0;
				return active && parity == 0 ? 1 : 0;
			};
			for ( const auto space : spaces )
			{
				const auto spelling = "mbarrier.test_wait.parity"
				    + std::string( order ) + std::string( space ) + ".b64";
				const auto address
				    = "%d, [" + std::string( barrier_operand( space ) ) + "], ";
				add_form( result, spelling, address + "%parity", 1,
				    std::string( setup ), epilogue, compute )
				    .target = order_target( order );
				add_form( result, spelling, address + ( space.empty() ? "0" : "1" ),
				    1, std::string( setup ), epilogue, compute )
				    .target = order_target( order );
			}
		}

		void pending_count_forms( std::vector<form>& result )
		{
			add_form( result, "mbarrier.pending_count.b64", "%d, %state", 32,
			    "\tcvt.u32.u64 %count, %raw_a;\n\tand.b32 %count, %count, 524287;\n"
			    "\tadd.u32 %count, %count, 300;\n"
			    "\tmbarrier.init.shared.b64 [%bar], %count;\n"
			    "\tcvt.u32.u64 %size, %raw_b;\n\tand.b32 %size, %size, 255;\n"
			    "\tadd.u32 %size, %size, 1;\n"
			    "\tmbarrier.arrive.noComplete.shared.b64 %state, [%bar], %size;\n",
			    "\tmbarrier.inval.shared.b64 [%bar];\n\tcvt.u64.u32 %value, %d;\n",
			    []( const form&, const input& values, bool active ) -> std::uint64_t
			    { return active ? ( values.a & 0x7ffff ) + 300 : output_sentinel; } );
		}

		// All lanes arrive, but only active lanes drop out. The next phase expects
		// 40 minus the number of active lanes in the block.
		void block_forms( std::vector<form>& result )
		{
			std::ostringstream epilogue;
			epilogue
			    << "\t@!%active mbarrier.arrive.shared.b64 _, [block_barrier];\n"
			    << "\tbar.sync 0;\n\t@!%leader bra leader_done;\n"
			    << "\tmbarrier.arrive.noComplete.shared.b64 _, [block_barrier], 7;\n"
			    << "\tmbarrier.arrive.shared.b64 %state, [block_barrier];\n"
			    << "\tmov.u32 %spins, 0;\nblock_spin:\n"
			    << "\tmbarrier.test_wait.shared.b64 %waited, [block_barrier], %state;\n"
			    << "\t@%waited bra block_spun;\n\tadd.u32 %spins, %spins, 1;\n"
			    << "\tsetp.lt.u32 %spinning, %spins, 1048576;\n"
			    << "\t@%spinning bra block_spin;\n"
			    << "block_spun:\n"
			    << "\tmbarrier.arrive.noComplete.shared.b64 %probe, [block_barrier], "
			       "1;\n"
			    << "\tmbarrier.pending_count.b64 %pending, %probe;\n"
			    << "\tselp.u32 %size, 65536, 0, %waited;\n"
			    << "\tadd.u32 %pending, %pending, %size;\n"
			    << "\tst.shared.u32 [block_count], %pending;\n"
			    << "leader_done:\n\tbar.sync 0;\n\tld.shared.u32 %pending, "
			       "[block_count];\n"
			    << "\tbar.sync 0;\n\t@%leader mbarrier.inval.shared.b64 "
			       "[block_barrier];\n"
			    << "\tcvt.u64.u32 %value, %pending;\n";
			auto& item = add_form( result, "mbarrier.arrive_drop.shared.b64",
			    "_, [block_barrier]", 64,
			    "\tsetp.eq.u32 %leader, %lane, 0;\n"
			    "\t@%leader mbarrier.init.shared.b64 [block_barrier], 40;\n\tbar.sync "
			    "0;\n",
			    epilogue.str(), nullptr );
			item.declarations += "\t.shared .align 8 .b64 block_barrier;\n"
			                     "\t.shared .align 4 .b32 block_count;\n";
			item.reference
			    = []( const form&, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				const auto first = thread - thread % 32;
				std::uint64_t active = 0;
				for ( std::size_t lane = first; lane < first + 32; ++lane )
				{
					active += is_active( launch_inputs[ lane ], guard_mode )
					    ? 1
					    : 0;
				}
				return ( 40 - active ) | 0x10000;
			};
		}

		// try_wait suspends only while the phase is incomplete: after phase 0 of a barrier
		// of two completes, the state of its first arrival and parity 0 are complete and
		// parity 1 times out incomplete.
		void try_wait_forms( std::vector<form>& result, std::string_view order )
		{
			const std::string epilogue = "\tselp.u64 %value, 1, 0, %d;\n"
			                             "\tmbarrier.inval.shared.b64 [%bar];\n";
			constexpr std::string_view setup
			    = "\tmbarrier.init.shared.b64 [%bar], 2;\n"
			      "\tmbarrier.arrive.shared.b64 %state, [%bar];\n"
			      "\tmbarrier.arrive.shared.b64 %scratch, [%bar];\n"
			      "\tcvt.u32.u64 %parity, %raw_c;\n\tcvt.u32.u64 %count, %raw_b;\n"
			      "\tand.b32 %count, %count, 1023;\n";
			const auto compute = []( const form& item, const input& values,
			                         bool active ) -> std::uint64_t
			{
				if ( !active )
				{
					return 0;
				}
				return item.instruction.find( "%parity" ) == std::string::npos
				        || ( values.c & 1 ) == 0
				    ? 1
				    : 0;
			};
			for ( std::size_t space = 0; space < spaces.size(); ++space )
			{
				const auto address = "%d, ["
				    + std::string( barrier_operand( spaces[ space ] ) ) + "], ";
				const auto hint = space == 1 ? ", 1000" : ", %count";
				for ( const bool parity : { false, true } )
				{
					const auto spelling = std::string( "mbarrier.try_wait" )
					    + ( parity ? ".parity" : "" ) + std::string( order )
					    + std::string( spaces[ space ] ) + ".b64";
					const auto phase
					    = std::string( parity ? "%parity" : "%state" );
					add_form( result, spelling, address + phase, 1,
					    std::string( setup ), epilogue, compute )
					    .target = 90;
					add_form( result, spelling, address + phase + hint, 1,
					    std::string( setup ), epilogue, compute )
					    .target = 90;
				}
			}
		}

		constexpr std::string_view transaction_setup
		    = "\tcvt.u32.u64 %count, %raw_a;\n\tand.b32 %count, %count, 524287;\n"
		      "\tadd.u32 %count, %count, 1;\n";

		// Even after all arrivals, outstanding transactions prevent phase completion
		// until complete_tx. Only arrive_drop lowers the next phase's expected count.
		void expect_tx_arrive_forms( std::vector<form>& result, std::string_view order )
		{
			for ( const bool drop : { false, true } )
			{
				for ( std::size_t space = 0; space < order_spaces.size(); ++space )
				{
					for ( const bool sink : { false, true } )
					{
						if ( !sink
						    && order_spaces[ space ] == ".shared::cluster" )
						{
							continue;
						}
						const std::string count
						    = ( space + ( sink ? 1 : 0 ) ) % 2 == 1
						    ? "48"
						    : "%count";
						std::ostringstream epilogue;
						epilogue
						    << read_pending
						    << "\tcvt.u64.u32 %value, %pending;\n"
						    << "\t@!%active mbarrier.arrive.shared.b64 "
						       "%scratch, "
						       "[%bar];\n"
						    << "\tmbarrier.arrive.shared.b64 %scratch, "
						       "[%bar];\n"
						    << "\tmbarrier.test_wait.shared.b64 %early, "
						       "[%bar], "
						       "%scratch;\n"
						    << "\t@%active mbarrier.complete_tx.shared.b64 "
						       "[%bar], "
						    << count << ";\n";
						write_spin( epilogue, "%scratch", "spin" );
						if ( !sink )
						{
							epilogue << "\t@%active "
							            "mbarrier.test_wait.shared.b64 "
							            "%late, "
							            "[%bar], %state;\n";
						}
						epilogue << read_pending
						         << "\tcvt.u64.u32 %probe, "
						            "%pending;\n\tshl.b64 %probe, "
						            "%probe, 16;\n\tor.b64 %value, %value, "
						            "%probe;\n";
						write_flag( epilogue, "%early", 8 );
						write_flag( epilogue, "%waited", 9 );
						write_flag( epilogue, "%late", 10 );
						epilogue << "\tmbarrier.inval.shared.b64 [%bar];\n";
						add_form( result,
						    std::string( drop ? "mbarrier.arrive_drop"
						                      : "mbarrier.arrive" )
						        + ".expect_tx" + std::string( order )
						        + std::string( order_spaces[ space ] )
						        + ".b64",
						    std::string( sink ? "_" : "%state" ) + ", ["
						        + std::string( barrier_operand(
						            order_spaces[ space ] ) )
						        + "], " + count,
						    64,
						    "\tmbarrier.init.shared.b64 [%bar], 3;\n"
						        + std::string( transaction_setup ),
						    epilogue.str(),
						    []( const form& item, const input&,
						        bool active ) -> std::uint64_t
						    {
							    const bool drop = item.instruction.find(
							                          "arrive_drop" )
							        != std::string::npos;
							    if ( !active )
							    {
								    return 3
								        | ( std::uint64_t{ 1 }
								            << 8 )
								        | ( std::uint64_t{ 1 }
								            << 9 )
								        | ( std::uint64_t{ 3 }
								            << 16 );
							    }
							    return 2 | ( std::uint64_t{ 1 } << 9 )
							        | ( std::uint64_t{
							                has_state( item ) }
							            << 10 )
							        | ( std::uint64_t{ drop ? 2u : 3u }
							            << 16 );
						    } )
						    .target = 90;
					}
				}
			}
		}

		void multicast_forms( std::vector<form>& result, std::string_view order )
		{
			for ( const auto opcode : { "mbarrier.arrive", "mbarrier.arrive_drop" } )
			{
				for ( const std::string_view space : { "", ".shared::cluster" } )
				{
					const auto add = [ & ]( std::string_view modifier,
					                     std::string_view args )
					{
						auto& item = result.emplace_back( make_form(
						    std::string( opcode ) + std::string( modifier )
						        + std::string( order )
						        + std::string( space )
						        + ".multicast::cluster::32b.b64",
						    make_scalar( 'u', 64 ),
						    "_, [" + std::string( barrier_operand( space ) )
						        + "], " + std::string( args ) ) );
						item.declarations = lane_declarations;
						item.body = barrier_body(
						    "\tmbarrier.init.shared.b64 [%bar], 4;\n"
						    "\tmov.u32 %count, 1;\n",
						    std::string( read_pending )
						        + "\tcvt.u64.u32 %value, %pending;\n" );
						item.target = 107;
						item.target_variant = 'f';
						item.doc_derived = true;
					};
					add( {}, "%count" );
					add( {}, "2, %count" );
					add( ".expect_tx", "32, 1" );
				}
			}
		}

		void transaction_forms( std::vector<form>& result, std::string_view order )
		{
			for ( std::size_t space = 0; space < order_spaces.size(); ++space )
			{
				const auto address = "["
				    + std::string( barrier_operand( order_spaces[ space ] ) )
				    + "], ";
				const std::string count = space % 2 == 1 ? "48" : "%count";
				std::ostringstream expect;
				expect
				    << "\tmbarrier.arrive.shared.b64 %scratch, [%bar];\n"
				    << "\tmbarrier.test_wait.shared.b64 %early, [%bar], %scratch;\n"
				    << "\t@%active mbarrier.complete_tx.shared.b64 [%bar], "
				    << count << ";\n";
				write_spin( expect, "%scratch", "spin" );
				write_flag( expect, "%early", 0 );
				write_flag( expect, "%waited", 1 );
				expect << "\tmbarrier.inval.shared.b64 [%bar];\n";
				add_form( result,
				    "mbarrier.expect_tx" + std::string( order )
				        + std::string( order_spaces[ space ] ) + ".b64",
				    address + count, 64,
				    "\tmbarrier.init.shared.b64 [%bar], 1;\n"
				        + std::string( transaction_setup ),
				    "\tmov.u64 %value, 0;\n" + expect.str(),
				    []( const form&, const input&, bool active ) -> std::uint64_t
				    { return active ? 2 : 3; } )
				    .target = 90;
				std::ostringstream complete;
				complete
				    << "\tmbarrier.test_wait.shared.b64 %early, [%bar], %state;\n"
				    << "\t@!%active mbarrier.complete_tx.shared.b64 [%bar], "
				    << count << ";\n";
				write_spin( complete, "%state", "spin" );
				write_flag( complete, "%early", 0 );
				write_flag( complete, "%waited", 1 );
				complete << "\tmbarrier.inval.shared.b64 [%bar];\n";
				add_form( result,
				    "mbarrier.complete_tx" + std::string( order )
				        + std::string( order_spaces[ space ] ) + ".b64",
				    address + count, 64,
				    "\tmbarrier.init.shared.b64 [%bar], 1;\n"
				        + std::string( transaction_setup )
				        + "\tmbarrier.expect_tx.shared.b64 [%bar], " + count
				        + ";\n\tmbarrier.arrive.shared.b64 %state, [%bar];\n",
				    "\tmov.u64 %value, 0;\n" + complete.str(),
				    []( const form&, const input&, bool active ) -> std::uint64_t
				    { return active ? 3 : 2; } )
				    .target = 90;
			}
		}
	}

	std::vector<form> mbarrier_forms()
	{
		std::vector<form> result;
		init_forms( result );
		invalidate_forms( result );
		arrive_forms( result, {} );
		counted_arrive_forms( result, ".noComplete", {} );
		counted_arrive_forms( result, ".noComplete", ".release.cta" );
		counted_arrive_forms( result, {}, {} );
		test_wait_forms( result, {} );
		parity_forms( result, {} );
		pending_count_forms( result );
		block_forms( result );
		multicast_forms( result, {} );
		try_wait_forms( result, {} );
		for ( const auto order : release_orders )
		{
			arrive_forms( result, order );
			counted_arrive_forms( result, {}, order );
			expect_tx_arrive_forms( result, order );
			multicast_forms( result, order );
			if ( order.starts_with( ".relaxed" ) )
			{
				transaction_forms( result, order );
			}
		}
		expect_tx_arrive_forms( result, {} );
		transaction_forms( result, {} );
		for ( const auto order : acquire_orders )
		{
			test_wait_forms( result, order );
			parity_forms( result, order );
			try_wait_forms( result, order );
		}
		return result;
	}
}
