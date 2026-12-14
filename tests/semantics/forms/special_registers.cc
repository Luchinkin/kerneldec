#include "families.hh"

#include <array>
#include <ostream>
#include <string>
#include <utility>

namespace kerneldec::semantics
{
	namespace
	{
		enum class special_register
		{
			thread,
			block_size,
			block,
			grid_size,
		};

		std::array<unsigned, 4> components( special_register kind, std::size_t thread )
		{
			switch ( kind )
			{
			case special_register::thread:
				return { static_cast<unsigned>( thread % 8 ),
				    static_cast<unsigned>( thread / 8 % 2 ),
				    static_cast<unsigned>( thread / 16 % 2 ) };
			case special_register::block_size:
				return { block[ 0 ], block[ 1 ], block[ 2 ], 0 };
			case special_register::block:
				return { static_cast<unsigned>( thread / 32 % 2 ),
				    static_cast<unsigned>( thread / 64 % 3 ),
				    static_cast<unsigned>( thread / 192 ) };
			case special_register::grid_size:
				return { grid[ 0 ], grid[ 1 ], grid[ 2 ], 0 };
			}
			std::unreachable();
		}

		// Each 8x2x2 block is exactly one warp, and warps take consecutive linear thread IDs,
		// so a probe thread's lane is its linear index within the block.
		std::uint64_t lane( std::size_t thread )
		{
			return thread % 32;
		}

		std::uint64_t lanes_below( std::size_t thread )
		{
			return ( std::uint64_t{ 1 } << lane( thread ) ) - 1;
		}

		std::uint64_t lanes_through( std::size_t thread )
		{
			return ( std::uint64_t{ 2 } << lane( thread ) ) - 1;
		}

		std::vector<input> guard_inputs()
		{
			return { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
		}

		form& add_move(
		    std::vector<form>& result, const scalar& type, std::string_view source )
		{
			auto& item = result.emplace_back(
			    make_form( "mov." + type.name, type, "%d, " + std::string( source ) ) );
			item.boundaries = guard_inputs();
			return item;
		}

		void add_exact( std::vector<form>& result, const scalar& type,
		    std::string_view source, lane_function compute )
		{
			add_move( result, type, source ).reference = lane_reference( compute );
		}

		template <unsigned Count, typename Read>
		void coordinate_copy( std::vector<form>& result, const scalar& type,
		    std::string_view source, Read read )
		{
			const auto vector = "v" + std::to_string( Count );
			auto& item
			    = result.emplace_back( make_form( "mov." + vector + "." + type.name,
			        type, "%v, " + std::string( source ) ) );
			item.declarations = "\t.reg ." + vector + " .b32 %v;\n";
			item.boundaries = standard_boundaries( 32 );
			item.body = []( const form& copy, std::ostream& out )
			{
				out << "\tmov.v" << Count << ".b32 %v, "
				    << ( Count == 2 ? "{%d,%d}" : "{%d,%d,%d,%d}" ) << ";\n";
				write_dispatch( out, copy.instruction );
				out << "done:\n\tshr.u32 %temp, %index, 2;\n\tand.b32 %temp, "
				       "%temp, "
				    << Count - 1 << ";\n\tmov.b32 %d, %v.x;\n";
				for ( unsigned i = 1; i < Count; ++i )
				{
					out << "\tsetp.eq.u32 %condition, %temp, " << i
					    << ";\n\tselp.b32 %d, %v." << "xyzw"[ i ]
					    << ", %d, %condition;\n";
				}
				write_value( out, copy );
				out << "\tst.global.u64 [%out], %value;\n";
			};
			item.reference = lane_reference(
			    [ read ]( const form&, const input& values, std::size_t thread )
			    { return read( values, thread, thread / 4 % Count ); } );
		}

		// The CPU cannot predict these register values. Test an ISA invariant instead,
		// initializing %d to violate it so a skipped read reports 0.
		form& add_property( std::vector<form>& result, const scalar& type,
		    std::string_view source, std::string declarations, std::string setup,
		    std::string check )
		{
			auto& item = add_move( result, type, source );
			item.declarations = std::move( declarations );
			item.body = [ setup = std::move( setup ), check = std::move( check ) ](
			                const form& probe, std::ostream& out )
			{
				out << setup;
				write_dispatch( out, probe.instruction );
				out << "done:\n"
				    << check << "\tselp.u64 %value, 1, 0, %condition;\n"
				    << "\tst.global.u64 [%out], %value;\n";
			};
			item.reference
			    = []( const form&, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{ return is_active( launch_inputs[ thread ], guard_mode ) ? 1 : 0; };
			return item;
		}

		enum class counter_part
		{
			low,
			high,
			full,
		};

		// A counter read lies between two reads of the 64-bit counter it belongs to
		// (ISA 10.23, 10.24, 10.28), compared modulo its width so wraparound is allowed.
		void add_monotonic( std::vector<form>& result, const scalar& type,
		    std::string_view source, std::string_view counter, counter_part part )
		{
			const auto bits = std::to_string( type.bits );
			const auto extract
			    = [ part ]( std::string_view wide, std::string_view narrow )
			{
				const auto from = std::string( wide );
				const auto to = std::string( narrow );
				switch ( part )
				{
				case counter_part::low:
					return "\tcvt.u32.u64 " + to + ", " + from + ";\n";
				case counter_part::high:
					return "\tshr.u64 " + from + ", " + from
					    + ", 32;\n\tcvt.u32.u64 " + to + ", " + from + ";\n";
				case counter_part::full:
					return "\tmov.b64 " + to + ", " + from + ";\n";
				}
				std::unreachable();
			};
			const auto read = "\tmov.u64 %start64, " + std::string( counter ) + ";\n";
			add_property( result, type, source,
			    "\t.reg .b64 %start64, %end64;\n\t.reg .b" + bits
			        + " %start, %end, %span, %elapsed;\n",
			    read + extract( "%start64", "%start" ) + "\tsub.u" + bits
			        + " %d, %start, 1;\n",
			    "\tmov.u64 %end64, " + std::string( counter ) + ";\n"
			        + extract( "%end64", "%end" ) + "\tsub.u" + bits
			        + " %span, %end, %start;\n\tsub.u" + bits
			        + " %elapsed, %d, %start;\n\tsetp.ls.u" + bits
			        + " %condition, %elapsed, %span;\n" );
		}

		// %gridid is fixed for the grid (ISA 10.10); legacy 16/32-bit reads return its low
		// bits.
		void add_grid_launch( std::vector<form>& result, const scalar& type )
		{
			const auto bits = std::to_string( type.bits );
			const auto narrow = type.bits == 64
			    ? std::string( "\tmov.b64 %expected, %first;\n" )
			    : "\tcvt.u" + bits + ".u64 %expected, %first;\n";
			add_property( result, type, "%gridid",
			    "\t.reg .b64 %first;\n\t.reg .b" + bits + " %expected;\n",
			    "\tmov.u64 %first, %gridid;\n" + narrow + "\tadd.u" + bits
			        + " %d, %expected, 1;\n",
			    "\tsetp.eq.u" + bits + " %condition, %d, %expected;\n" );
		}

		// %envreg<n> is initialized by the driver before launch and is read-only (ISA 10.27).
		void add_environment(
		    std::vector<form>& result, const scalar& type, unsigned index )
		{
			const auto name = "%envreg" + std::to_string( index );
			add_property( result, type, name, "\t.reg .b32 %expected;\n",
			    "\tmov.b32 %expected, " + name + ";\n\tadd.u32 %d, %expected, 1;\n",
			    "\tsetp.eq.u32 %condition, %d, %expected;\n" );
		}

		void add_bounded( std::vector<form>& result, const scalar& type,
		    std::string_view index, std::string_view count )
		{
			add_property( result, type, index, {}, "\tmov.b32 %d, 4294967295;\n",
			    "\tmov.u32 %temp, " + std::string( count )
			        + ";\n\tsetp.lo.u32 %condition, %d, %temp;\n" );
			add_property( result, type, count, {}, "\tmov.b32 %d, 0;\n",
			    "\tmov.u32 %temp, " + std::string( index )
			        + ";\n\tsetp.lo.u32 %condition, %temp, %d;\n" );
		}

		// %reserved_smem_offset_* (ISA 10.29): the region [begin, end) lies within the
		// reserved capacity, offsets point into it, and no supported device reserves 256 KiB.
		void add_reserved( std::vector<form>& result, const scalar& type )
		{
			constexpr std::string_view bounds
			    = "\tmov.u32 %begin, %reserved_smem_offset_begin;\n"
			      "\tmov.u32 %end, %reserved_smem_offset_end;\n"
			      "\tmov.u32 %cap, %reserved_smem_offset_cap;\n"
			      "\tsub.u32 %span, %end, %begin;\n"
			      "\tsetp.le.u32 %ordered, %begin, %end;\n"
			      "\tsetp.le.u32 %fits, %span, %cap;\n"
			      "\tand.pred %ordered, %ordered, %fits;\n"
			      "\tsetp.lt.u32 %fits, %cap, 262144;\n"
			      "\tand.pred %ordered, %ordered, %fits;\n";
			const auto declarations
			    = std::string( "\t.reg .b32 %begin, %end, %cap, %span;\n\t.reg .pred "
			                   "%ordered, %fits;\n" );
			const auto add = [ & ]( std::string_view source, std::string_view equal )
			{
				auto& item = add_property( result, type, source, declarations,
				    "\tmov.b32 %d, 4294967295;\n",
				    std::string( bounds ) + "\tsetp.eq.u32 %fits, %d, "
				        + std::string( equal )
				        + ";\n\tand.pred %condition, %ordered, %fits;\n" );
				item.target = 80;
			};
			add( "%reserved_smem_offset_begin", "%begin" );
			add( "%reserved_smem_offset_end", "%end" );
			add( "%reserved_smem_offset_cap", "%cap" );
			for ( const auto* offset :
			    { "%reserved_smem_offset_0", "%reserved_smem_offset_1" } )
			{
				auto& item = add_property( result, type, offset, declarations,
				    "\tmov.b32 %d, 4294967295;\n",
				    std::string( bounds )
				        + "\tsetp.ge.u32 %fits, %d, %begin;\n\tand.pred %ordered, "
				          "%ordered, %fits;\n\tsetp.le.u32 %fits, %d, "
				          "%end;\n\tand.pred "
				          "%condition, %ordered, %fits;\n" );
				item.target = 80;
			}
		}

		// %aggr_smem_size (ISA 10.31) is the user static and dynamic allocation plus the
		// reserved region: measured on sm_120 as the reserved capacity plus the exact static
		// and dynamic bytes, which %total_smem_size rounds up to allocation units.
		void add_aggregate( std::vector<form>& result, const scalar& type )
		{
			auto& item = add_property( result, type, "%aggr_smem_size",
			    "\t.reg .b32 %low, %high;\n\t.reg .pred %fits;\n",
			    "\tmov.b32 %d, 4294967295;\n",
			    "\tmov.u32 %low, %reserved_smem_offset_cap;\n"
			    "\tmov.u32 %high, %total_smem_size;\n\tadd.u32 %high, %high, %low;\n"
			    "\tmov.u32 %temp, %dynamic_smem_size;\n\tadd.u32 %low, %low, %temp;\n"
			    "\tsetp.ge.u32 %condition, %d, %low;\n\tsetp.le.u32 %fits, %d, %high;\n"
			    "\tand.pred %condition, %condition, %fits;\n" );
			item.target = 90;
		}

		// %locality_domain_id (ISA 10.36) is below the device's domain count, which cannot
		// exceed its SM count; %locality_domain_supplemental_sm (ISA 10.37) is 0 or 1.
		void add_locality( std::vector<form>& result, const scalar& type )
		{
			auto& domain = add_property( result, type, "%locality_domain_id", {},
			    "\tmov.b32 %d, 4294967295;\n",
			    "\tmov.u32 %temp, %nsmid;\n\tsetp.lo.u32 %condition, %d, %temp;\n" );
			domain.target = 100;
			auto& supplemental
			    = add_property( result, type, "%locality_domain_supplemental_sm", {},
			        "\tmov.b32 %d, 2;\n", "\tsetp.le.u32 %condition, %d, 1;\n" );
			supplemental.target = 100;
		}

		enum class cluster_register
		{
			cluster,
			cluster_count,
			block,
			block_count,
		};

		std::uint64_t cluster_component( cluster_register kind, unsigned component,
		    const std::array<unsigned, 3>& shape, std::size_t thread )
		{
			const auto position
			    = components( special_register::block, thread )[ component ];
			switch ( kind )
			{
			case cluster_register::cluster:
				return position / shape[ component ];
			case cluster_register::cluster_count:
				return grid[ component ] / shape[ component ];
			case cluster_register::block:
				return position % shape[ component ];
			case cluster_register::block_count:
				return shape[ component ];
			}
			std::unreachable();
		}

		// %cluster_ctarank counts x fastest, then y, then z (measured).
		std::uint64_t cluster_rank(
		    const std::array<unsigned, 3>& shape, std::size_t thread )
		{
			const auto x
			    = cluster_component( cluster_register::block, 0, shape, thread );
			const auto y
			    = cluster_component( cluster_register::block, 1, shape, thread );
			const auto z
			    = cluster_component( cluster_register::block, 2, shape, thread );
			return x + shape[ 0 ] * ( y + shape[ 1 ] * z );
		}

		// Cluster registers need PTX 7.8 and sm_90. `launch` is the cuLaunchKernelEx cluster
		// shape and `declared` the `.reqnctapercluster` shape of `directives`; without either,
		// every CTA forms an implicit 1x1x1 cluster.
		void add_cluster_registers( std::vector<form>& result,
		    std::array<unsigned, 3> launch, bool all_types, std::string directives = {},
		    std::array<unsigned, 3> declared = {} )
		{
			const bool explicit_cluster = launch[ 0 ] != 0 || declared[ 0 ] != 0;
			const auto shape = launch[ 0 ] != 0 ? launch
			    : declared[ 0 ] != 0            ? declared
			                                    : std::array<unsigned, 3>{ 1, 1, 1 };
			const auto prepare = [ & ]( form& item )
			{
				item.target = 90;
				item.cluster = launch;
				item.entry_directives = directives;
			};
			for ( const char kind : all_types ? std::string_view( "ubs" ) : "u" )
			{
				const auto t = make_scalar( kind, 32 );
				for ( const auto& [ name, register_kind ] :
				    std::array{ std::pair{ "clusterid", cluster_register::cluster },
				        std::pair{ "nclusterid", cluster_register::cluster_count },
				        std::pair{ "cluster_ctaid", cluster_register::block },
				        std::pair{
				            "cluster_nctaid", cluster_register::block_count } } )
				{
					if ( all_types && kind == 'u' )
					{
						coordinate_copy<4>( result, t,
						    "%" + std::string( name ),
						    [ register_kind, shape ]( const input&,
						        std::size_t thread, std::size_t i )
						    {
							    return i == 3
							        ? 0
							        : cluster_component( register_kind,
							              static_cast<unsigned>( i ),
							              shape, thread );
						    } );
						prepare( result.back() );
					}
					for ( unsigned component = 0; component < 3; ++component )
					{
						auto& item = add_move( result, t,
						    "%" + std::string( name ) + "."
						        + "xyz"[ component ] );
						prepare( item );
						item.reference = lane_reference(
						    [ register_kind, component, shape ](
						        const form&, const input&,
						        std::size_t thread ) -> std::uint64_t
						    {
							    return cluster_component( register_kind,
							        component, shape, thread );
						    } );
					}
				}
				auto& rank = add_move( result, t, "%cluster_ctarank" );
				prepare( rank );
				rank.reference = lane_reference(
				    [ shape ]( const form&, const input&, std::size_t thread )
				    { return cluster_rank( shape, thread ); } );
				auto& count = add_move( result, t, "%cluster_nctarank" );
				prepare( count );
				count.reference
				    = lane_reference( [ shape ]( const form&, const input&,
				                          std::size_t ) -> std::uint64_t
				        { return shape[ 0 ] * shape[ 1 ] * shape[ 2 ]; } );
			}
			auto& item = result.emplace_back( make_form(
			    "mov.pred", { "pred", 1, false }, "%d, %is_explicit_cluster" ) );
			item.boundaries = guard_inputs();
			prepare( item );
			item.reference = lane_reference(
			    [ explicit_cluster ]( const form&, const input&, std::size_t )
			    { return std::uint64_t{ explicit_cluster }; } );
		}
	}

	std::vector<form> special_register_forms()
	{
		std::vector<form> result;
		for ( const unsigned bits : { 16u, 32u } )
		{
			for ( const char kind : { 'u', 'b', 's' } )
			{
				const auto t = make_scalar( kind, bits );
				for ( const auto& [ name, register_kind ] :
				    std::array{ std::pair{ "tid", special_register::thread },
				        std::pair{ "ntid", special_register::block_size },
				        std::pair{ "ctaid", special_register::block },
				        std::pair{ "nctaid", special_register::grid_size } } )
				{
					const auto source = "%" + std::string( name );
					if ( bits == 32 )
					{
						coordinate_copy<4>( result, t, source,
						    [ special = register_kind ]( const input&,
						        std::size_t thread, std::size_t i )
						    {
							    return components(
							        special, thread )[ i ];
						    } );
					}
					for ( unsigned component = 0; component < 4; ++component )
					{
						auto& item = add_move(
						    result, t, source + "." + "xyzw"[ component ] );
						item.reference = lane_reference(
						    [ special = register_kind, component ](
						        const form&, const input&,
						        std::size_t thread ) -> std::uint64_t
						    {
							    return components(
							        special, thread )[ component ];
						    } );
					}
				}
				add_grid_launch( result, t );
			}
		}
		for ( const char kind : { 'u', 'b', 's' } )
		{
			const auto t = make_scalar( kind, 32 );
			add_exact( result, t, "%laneid",
			    []( const form&, const input&, std::size_t thread )
			    { return lane( thread ); } );
			add_exact( result, t, "%lanemask_eq",
			    []( const form&, const input&, std::size_t thread )
			    { return std::uint64_t{ 1 } << lane( thread ); } );
			add_exact( result, t, "%lanemask_lt",
			    []( const form&, const input&, std::size_t thread )
			    { return lanes_below( thread ); } );
			add_exact( result, t, "%lanemask_le",
			    []( const form&, const input&, std::size_t thread )
			    { return lanes_through( thread ); } );
			add_exact( result, t, "%lanemask_ge",
			    []( const form&, const input&, std::size_t thread )
			    { return ~lanes_below( thread ); } );
			add_exact( result, t, "%lanemask_gt",
			    []( const form&, const input&, std::size_t thread )
			    { return ~lanes_through( thread ); } );
			// The harness launches every probe without dynamic shared memory.
			add_exact( result, t, "%dynamic_smem_size",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{}; } );
			// Allocation units are 128 or 256 bytes (ISA 10.30) and no supported device
			// gives a CTA 256 KiB, so the size is a multiple of 128 below 2^18.
			add_property( result, t, "%total_smem_size", {}, "\tmov.b32 %d, 1;\n",
			    "\tand.b32 %temp, %d, 4294705279;\n\tsetp.eq.u32 %condition, %temp, "
			    "0;\n" );
			add_bounded( result, t, "%warpid", "%nwarpid" );
			add_bounded( result, t, "%smid", "%nsmid" );
			add_monotonic( result, t, "%clock", "%clock64", counter_part::low );
			add_monotonic( result, t, "%clock_hi", "%clock64", counter_part::high );
			add_monotonic(
			    result, t, "%globaltimer_lo", "%globaltimer", counter_part::low );
			add_monotonic(
			    result, t, "%globaltimer_hi", "%globaltimer", counter_part::high );
			for ( unsigned index = 0; index < 32; ++index )
			{
				add_environment( result, t, index );
			}
			add_reserved( result, t );
			add_aggregate( result, t );
			add_locality( result, t );
			const auto wide = make_scalar( kind, 64 );
			// %pm<n> values are undefined (ISA 10.25, 10.26): each read only has to lie
			// between two reads of its 64-bit counter, whose low half it is.
			for ( unsigned index = 0; index < 8; ++index )
			{
				const auto name = "%pm" + std::to_string( index );
				add_monotonic( result, t, name, name + "_64", counter_part::low );
				add_monotonic(
				    result, wide, name + "_64", name + "_64", counter_part::full );
			}
			add_grid_launch( result, wide );
			add_monotonic( result, wide, "%clock64", "%clock64", counter_part::full );
			add_monotonic(
			    result, wide, "%globaltimer", "%globaltimer", counter_part::full );
			// The harness launches without CUDA device graphs (ISA 10.33).
			add_exact( result, wide, "%current_graph_exec",
			    []( const form&, const input&, std::size_t )
			    { return std::uint64_t{}; } );
		}
		const auto word = make_scalar( 'b', 32 );
		coordinate_copy<4>( result, word, "{%tid.w,%tid.z,%tid.y,%tid.x}",
		    []( const input&, std::size_t thread, std::size_t i )
		    { return components( special_register::thread, thread )[ 3 - i ]; } );
		coordinate_copy<2>( result, word, "{%ntid.z,%a}",
		    []( const input& values, std::size_t, std::size_t i )
		    { return i == 0 ? block[ 2 ] : values.a; } );
		coordinate_copy<2>( result, word, "{%laneid,%ntid.y}",
		    []( const input&, std::size_t thread, std::size_t i )
		    { return i == 0 ? lane( thread ) : block[ 1 ]; } );
		auto& packed
		    = result.emplace_back( make_form( "mov.b64", word, "%d, {%ntid.x,%b}", 64 ) );
		packed.boundaries = standard_boundaries( 32 );
		packed.reference
		    = lane_reference( []( const form&, const input& values, std::size_t )
		        { return block[ 0 ] | ( values.b << 32 ); } );
		add_cluster_registers( result, {}, false );
		add_cluster_registers( result, { 1, 1, 1 }, false );
		add_cluster_registers( result, { 2, 1, 1 }, false );
		add_cluster_registers( result, { 2, 1, 2 }, true );
		add_cluster_registers( result, {}, false,
		    ".explicitcluster\n.reqnctapercluster 2, 1, 2\n", { 2, 1, 2 } );
		add_cluster_registers( result, { 2, 1, 1 }, false, ".explicitcluster\n" );
		add_cluster_registers(
		    result, { 2, 1, 2 }, false, ".maxntid 32, 1, 1\n.maxclusterrank 4\n" );
		return result;
	}
}
