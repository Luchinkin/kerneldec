#include "families.hh"

#include <ostream>
#include <string_view>

namespace kerneldec::semantics
{
	namespace
	{
		constexpr std::string_view fallthrough_marker = "\tmov.u64 %d, 7;\n";
		constexpr std::uint64_t fallthrough_value = 7;
		constexpr std::uint64_t branch_target_value = 11;

		// The .uni promise covers the guard and, for brx.idx, the target index.
		std::vector<input> uniform_inputs()
		{
			std::vector<input> result;
			result.reserve( 4 * 32 );
			for ( unsigned warp = 0; warp < 4; ++warp )
			{
				result.insert(
				    result.end(), 32, input{ warp & 1u, 0, 0, warp >> 1 } );
			}
			return result;
		}
	}

	std::vector<form> control_forms()
	{
		std::vector<form> result;
		const auto address_type = make_scalar( 'u', 64 );
		const auto boundaries = standard_boundaries( address_type.bits );
		auto& branch = result.emplace_back( make_form( "bra", address_type, "taken" ) );
		branch.boundaries = boundaries;
		branch.body = []( const form& item, std::ostream& out )
		{
			write_dispatch( out, item.instruction, fallthrough_marker );
			out << "taken:\n\tmov.u64 %d, " << branch_target_value << ";\n";
			write_result( out, item );
		};
		branch.reference = []( const form&, std::span<const input> launch_inputs,
		                       std::size_t thread, unsigned guard_mode ) -> std::uint64_t
		{
			return is_active( launch_inputs[ thread ], guard_mode )
			    ? branch_target_value
			    : fallthrough_value;
		};
		auto& ret = result.emplace_back( make_form( "ret", address_type, "" ) );
		ret.instruction = "ret;";
		ret.boundaries = boundaries;
		ret.body = []( const form& item, std::ostream& out )
		{
			write_dispatch( out, item.instruction, fallthrough_marker );
			write_result( out, item );
		};
		ret.reference = []( const form&, std::span<const input> launch_inputs,
		                    std::size_t thread, unsigned guard_mode ) -> std::uint64_t
		{
			return is_active( launch_inputs[ thread ], guard_mode ) ? output_sentinel
			                                                        : fallthrough_value;
		};
		for ( const auto spelling : { "bra.uni", "ret.uni" } )
		{
			const bool branch_form = std::string_view( spelling ) == "bra.uni";
			auto& uniform = result.emplace_back(
			    make_form( spelling, address_type, branch_form ? "taken" : "" ) );
			if ( !branch_form )
			{
				uniform.instruction = "ret.uni;";
			}
			uniform.boundaries = uniform_inputs();
			uniform.body = [ branch_form ]( const form& item, std::ostream& out )
			{
				write_dispatch( out, item.instruction, fallthrough_marker );
				if ( branch_form )
				{
					out << "taken:\n\tmov.u64 %d, " << branch_target_value
					    << ";\n";
				}
				write_result( out, item );
			};
			uniform.reference
			    = [ branch_form ]( const form&, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				if ( !is_active( launch_inputs[ thread ], guard_mode ) )
				{
					return fallthrough_value;
				}
				return branch_form ? branch_target_value : output_sentinel;
			};
		}
		// PTX leaves out-of-range brx.idx targets undefined.
		for ( const bool uniform : { false, true } )
		{
			auto& indexed = result.emplace_back( make_form(
			    uniform ? "brx.idx.uni" : "brx.idx", address_type, "%slot, targets" ) );
			indexed.declarations = "\t.reg .b32 %slot;\n";
			indexed.boundaries = uniform ? uniform_inputs() : boundaries;
			indexed.body = []( const form& item, std::ostream& out )
			{
				out << "\tcvt.u32.u64 %slot, %a;\n\tand.b32 %slot, %slot, 1;\n"
				    << "targets: .branchtargets even, odd;\n";
				write_dispatch( out, item.instruction, fallthrough_marker );
				out << "even:\n\tmov.u64 %d, 21;\n\tbra done;\nodd:\n\tmov.u64 %d, "
				       "22;\n";
				write_result( out, item );
			};
			indexed.reference
			    = []( const form&, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				if ( !is_active( values, guard_mode ) )
				{
					return fallthrough_value;
				}
				return ( values.a & 1 ) != 0 ? 22 : 21;
			};
		}
		auto& loop = result.emplace_back( make_form( "bra", address_type, "hot" ) );
		loop.declarations = "\t.pragma \"mma_throughput\";\n";
		loop.boundaries = boundaries;
		loop.body = []( const form& item, std::ostream& out )
		{
			write_dispatch( out, item.instruction );
			out << "hot:\n\tmov.u32 %temp, 32;\n\tmov.u64 %d, %a;\n"
			       "again:\n\t.pragma \"frequency 32\";\n"
			       "\tadd.u64 %d, %d, %b;\n\tsub.u32 %temp, %temp, 1;\n"
			       "\tsetp.ne.u32 %condition, %temp, 0;\n\t@%condition bra again;\n";
			write_result( out, item );
		};
		loop.reference = lane_reference( []( const form&, const input& values, std::size_t )
		    { return values.a + 32 * values.b; } );

		// Keep spilling in the sm_75 whole-program shard, apart from recursive calls.
		auto& spilling
		    = result.emplace_back( make_form( "xor.b64", address_type, "%d, %a, %b" ) );
		spilling.target = 75;
		spilling.entry_directives = ".reqntid 8, 2, 2\n";
		spilling.declarations = "\t.pragma \"enable_smem_spilling\";\n";
		spilling.boundaries = boundaries;
		spilling.reference
		    = lane_reference( []( const form&, const input& values, std::size_t )
		        { return values.a ^ values.b; } );

		auto& masked = result.emplace_back(
		    make_form( "ld.global.u32", make_scalar( 'u', 32 ), "%d, [%in]" ) );
		masked.boundaries = { { 0xa5123456, 0, 0, 0 }, { 0x5a123456, 0, 0, 1 },
		    { 0xff000000, 0, 0, 1 }, { 0x00ffffff, 0, 0, 0 } };
		masked.body = []( const form& item, std::ostream& out )
		{
			// Predicate the load and mask, not the pragma, to preserve inactive lanes.
			out << "\tsetp.eq.u32 %dispatch, %mode, 2;\n"
			       "\txor.pred %condition, %guard, %dispatch;\n"
			       "\tsetp.eq.or.u32 %condition, %mode, 0, %condition;\n"
			       "\t.pragma \"used_bytes_mask 0x7\";\n\t@%condition "
			    << item.instruction << "\n\t@%condition and.b32 %d, %d, 0xffffff;\n";
			write_result( out, item );
		};
		masked.reference
		    = lane_reference( []( const form&, const input& values, std::size_t )
		        { return values.a & 0xffffffu; } );
		return result;
	}
}
