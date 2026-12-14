#include "inventory.hh"

#include "ptx/instruction_table.hh"

#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <iterator>
#include <map>
#include <ostream>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace kerneldec::semantics
{
	namespace
	{
		std::string conversion( std::string_view opcode )
		{
			// ISA 9.7.10.24 allows qualifiers on either side, but type order matters.
			constexpr std::string_view qualifiers[]{ ".rn", ".rz", ".rm", ".rp", ".rna",
			    ".rs", ".rni", ".rzi", ".rmi", ".rpi", ".ftz", ".sat", ".satfinite",
			    ".relu", ".pzo", ".scaled::n1::ue8m0", ".scaled::n2::ue8m0" };
			std::array<bool, std::size( qualifiers )> present{};
			std::string types;
			for ( auto rest = opcode.substr( 3 ); !rest.empty(); )
			{
				const auto token = rest.substr( 0, rest.find( '.', 1 ) );
				const auto found = std::ranges::find( qualifiers, token );
				if ( found == std::end( qualifiers ) )
				{
					types += token;
				}
				else
				{
					present[ static_cast<std::size_t>( found - qualifiers ) ]
					    = true;
				}
				rest.remove_prefix( token.size() );
			}
			std::string name = "cvt";
			for ( std::size_t index = 0; index < present.size(); ++index )
			{
				if ( present[ index ] )
				{
					name += qualifiers[ index ];
				}
			}
			name += types;
			return name;
		}

		std::string canonical(
		    const ptx::instruction& instruction, std::string_view opcode )
		{
			const auto view = ptx::describe_instruction( instruction.operation );
			// Most rules describe a family, not every modifier of the decoded opcode.
			if ( view.memory_hints )
			{
				return ptx::mnemonic_name( view );
			}
			// Plain .nc loads without additional hints still have cache-order aliases.
			constexpr std::pair<std::string_view, std::string_view> aliases[]{
			    { "ld.global.nc.ca.", "ld.global.ca.nc." },
			    { "ld.global.nc.cg.", "ld.global.cg.nc." },
			    { "ld.global.nc.cs.", "ld.global.cs.nc." } };
			for ( const auto& [ alias, prefix ] : aliases )
			{
				if ( opcode.starts_with( alias ) )
				{
					return std::string( prefix ).append(
					    opcode.substr( alias.size() ) );
				}
			}
			// Integer add/sub/min/max allow .sat or .relu on either side of the type.
			if ( opcode.ends_with( ".sat" ) || opcode.ends_with( ".relu" ) )
			{
				const auto base = opcode.substr( 0, opcode.find( '.' ) );
				const auto suffix = opcode.rfind( '.' );
				const auto type
				    = opcode.substr( base.size(), suffix - base.size() );
				if ( ( base == "add" || base == "sub" || base == "min"
				         || base == "max" )
				    && ( type.starts_with( ".s" ) || type.starts_with( ".u" ) ) )
				{
					std::string name( base );
					name += opcode.substr( suffix );
					name += type;
					return name;
				}
			}
			if ( opcode.starts_with( "cvt." ) && !opcode.starts_with( "cvt.pack." ) )
			{
				return conversion( opcode );
			}
			// Dense and sparse integer WGMMA accept .satfinite before or after D.A.B.
			constexpr std::string_view saturation = ".satfinite";
			if ( opcode.starts_with( "wgmma.mma_async." )
			    && opcode.ends_with( saturation ) )
			{
				opcode.remove_suffix( saturation.size() );
				std::string name( opcode );
				name.insert( opcode.find( ".s32." ), saturation );
				return name;
			}
			return std::string( opcode );
		}

		enum class group : std::size_t
		{
			integer,
			floating,
			half,
			bits,
			logic,
			mixed,
			comparison,
			move,
			convert,
			pack,
			memory,
			cache,
			atomic,
			async_copy,
			mbarrier,
			bulk,
			sparse,
			cluster,
			warp,
			video,
			texture,
			matrix,
			wgmma,
			tcgen05,
			multimem,
			fabric,
			control,
			stack,
			unclassified
		};

		constexpr std::string_view group_names[]{
		    "Integer arithmetic (carry, packed, `clmad`)",
		    "Single/double floating point (`.f32x2`)", "Half-precision arithmetic",
		    "Bit manipulation", "Logic and shift",
		    "Mixed-precision and alternate floating point", "Comparison and selection",
		    "`mov`", "`cvt`", "`cvt.pack`", "`ld`/`ldu`/`st`/`st.async`/`cvta`/`isspacep`",
		    "Cache hints and policies", "`atom`/`red`/`red.async`", "`cp.async`",
		    "`mbarrier`",
		    "Bulk and tensor copies, `st.bulk`, `tensormap`, "
		    "`fence.proxy.{async,tensormap}`",
		    "`spcompress`/`spdecompress`",
		    "Cluster control (`mapa`, `getctarank`, `barrier.cluster`, `fence.cluster`)",
		    "Warp, synchronization, thread control", "Video", "Texture and surface",
		    "`mma`/`wmma`/`ldmatrix`/`stmatrix`/`movmatrix`", "`wgmma`", "`tcgen05`",
		    "`multimem`", "`fabric`", "`bra`/`brx`/`ret`/`call`",
		    "`alloca`/`stacksave`/`stackrestore`", "Unclassified" };
		static_assert(
		    std::size( group_names ) == std::to_underlying( group::unclassified ) + 1 );

		group classify( std::string_view name, std::string_view base )
		{
			const auto is = [ base ]( std::initializer_list<std::string_view> values )
			{ return std::ranges::contains( values, base ); };
			if ( base == "ld" || base == "st" )
			{
				return name == "st.bulk" || name.starts_with( "st.bulk." )
				    ? group::bulk
				    : group::memory;
			}
			if ( is( { "ldu", "cvta", "isspacep" } ) )
			{
				return group::memory;
			}
			if ( is( { "atom", "red" } ) )
			{
				return group::atomic;
			}
			if ( base == "cp" )
			{
				return name.contains( ".bulk." ) ? group::bulk : group::async_copy;
			}
			if ( base == "tensormap" || name == "fence.proxy.async"
			    || name.starts_with( "fence.proxy.async." )
			    || name.starts_with( "fence.proxy.tensormap::" ) )
			{
				return group::bulk;
			}
			if ( base == "mbarrier" )
			{
				return group::mbarrier;
			}
			if ( is( { "prefetch", "prefetchu", "applypriority", "discard",
			         "createpolicy" } ) )
			{
				return group::cache;
			}
			if ( is( { "mapa", "getctarank" } )
			    || name.starts_with( "barrier.cluster." ) || name == "fence.cluster"
			    || name == "fence.sc.cluster" || name == "fence.acq_rel.cluster"
			    || name == "fence.mbarrier_init.release.cluster" )
			{
				return group::cluster;
			}
			if ( is( { "bar", "barrier", "membar", "fence", "exit", "trap", "brkpt",
			         "nanosleep", "shfl", "vote", "activemask", "redux", "match",
			         "elect", "griddepcontrol", "pmevent", "setmaxnreg", "trace",
			         "clusterlaunchcontrol" } ) )
			{
				return group::warp;
			}
			if ( is( { "spcompress", "spdecompress" } ) )
			{
				return group::sparse;
			}
			if ( is( { "tex", "tld4", "txq", "istypep", "suld", "sust", "suq",
			         "sured" } ) )
			{
				return group::texture;
			}
			if ( is( { "set", "setp", "selp", "slct" } ) )
			{
				return group::comparison;
			}
			if ( base == "mov" )
			{
				return group::move;
			}
			if ( base == "cvt" )
			{
				return name.starts_with( "cvt.pack." ) ? group::pack
				                                       : group::convert;
			}
			if ( is( { "add", "sub", "mul", "mad", "min", "max", "neg", "abs", "div",
			         "fma", "rcp", "sqrt", "rsqrt", "sin", "cos", "lg2", "ex2", "tanh",
			         "copysign", "testp" } ) )
			{
				// Mixed arithmetic names multiple floating types, or four-lane FP8 results.
				if ( name.contains( ".f32." ) || name.contains( ".f32x2." )
				    || name.contains( ".f16x2." ) || name.contains( ".bf16x2." )
				    || name.contains( ".e4m3x4" ) || name.contains( ".e5m2x4" ) )
				{
					return group::mixed;
				}
				if ( name.contains( ".f16" ) || name.contains( ".bf16" ) )
				{
					return group::half;
				}
				return name.contains( ".f32" ) || name.contains( ".f64" )
				    ? group::floating
				    : group::integer;
			}
			if ( is( { "rem", "mul24", "mad24", "sad", "clmad", "addc", "subc", "madc",
			         "dp4a", "dp2a" } ) )
			{
				return group::integer;
			}
			if ( is( { "popc", "clz", "bfind", "brev", "cnot", "bfe", "bfi", "prmt",
			         "fns", "szext", "bmsk" } ) )
			{
				return group::bits;
			}
			if ( is( { "and", "or", "xor", "not", "shl", "shr", "lop3", "shf" } ) )
			{
				return group::logic;
			}
			if ( is( { "vadd", "vsub", "vabsdiff", "vmin", "vmax", "vshl", "vshr",
			         "vmad", "vset", "vadd2", "vsub2", "vavrg2", "vabsdiff2", "vmin2",
			         "vmax2", "vset2", "vadd4", "vsub4", "vavrg4", "vabsdiff4", "vmin4",
			         "vmax4", "vset4" } ) )
			{
				return group::video;
			}
			if ( is( { "mma", "wmma", "ldmatrix", "stmatrix", "movmatrix" } ) )
			{
				return group::matrix;
			}
			if ( base == "wgmma" )
			{
				return group::wgmma;
			}
			if ( base == "tcgen05" )
			{
				return group::tcgen05;
			}
			if ( base == "multimem" )
			{
				return group::multimem;
			}
			if ( base == "fabric" )
			{
				return group::fabric;
			}
			if ( is( { "bra", "brx", "ret", "call" } ) )
			{
				return group::control;
			}
			if ( is( { "alloca", "stacksave", "stackrestore" } ) )
			{
				return group::stack;
			}
			return group::unclassified;
		}

		enum class memory_window : std::size_t
		{
			global_load,
			global_store,
			shared,
			shared_cta,
			shared_cluster,
			local,
			constant,
			kernel_load,
			function_load,
			parameter_store,
			async_store,
			uniform,
			address
		};

		constexpr std::string_view window_names[]{ "global/generic loads",
		    "global/generic stores", ".shared", ".shared::cta", ".shared::cluster",
		    ".local", ".const", "parameter kernel-window loads", "parameter ::func loads",
		    "parameter stores", "st.async", "ldu", "address conversions and tests" };

		memory_window window_of( std::string_view name, std::string_view base )
		{
			if ( base == "cvta" || base == "isspacep" )
			{
				return memory_window::address;
			}
			if ( base == "ldu" )
			{
				return memory_window::uniform;
			}
			if ( name.starts_with( "st.async." ) )
			{
				return memory_window::async_store;
			}
			if ( name.contains( ".param" ) )
			{
				if ( base == "st" )
				{
					return memory_window::parameter_store;
				}
				return name.contains( ".param::func." )
				    ? memory_window::function_load
				    : memory_window::kernel_load;
			}
			if ( name.contains( ".shared::cluster." ) )
			{
				return memory_window::shared_cluster;
			}
			if ( name.contains( ".shared::cta." ) )
			{
				return memory_window::shared_cta;
			}
			if ( name.contains( ".shared." ) )
			{
				return memory_window::shared;
			}
			if ( name.contains( ".local." ) )
			{
				return memory_window::local;
			}
			if ( name.contains( ".const." ) )
			{
				return memory_window::constant;
			}
			return base == "ld" ? memory_window::global_load
			                    : memory_window::global_store;
		}

		void sort_unique( std::vector<std::string>& names )
		{
			std::ranges::sort( names );
			names.erase( std::unique( names.begin(), names.end() ), names.end() );
		}

		using choices = std::span<const std::string_view>;
		constexpr std::string_view load_orders[]{ ".weak", ".volatile", ".relaxed",
		    ".acquire", ".mmio.relaxed", ".mmio.acquire", "" };
		constexpr std::string_view store_orders[]{ ".weak", ".volatile", ".relaxed",
		    ".release", ".mmio.relaxed", ".mmio.release", "" };
		constexpr std::string_view scopes[]{ ".cta", ".cluster", ".gpu", ".sys", "" };
		constexpr std::string_view spaces[]{ ".global", "" };
		constexpr std::string_view load_cache[]{ ".ca", ".cg", ".cs", ".lu", ".cv", "" };
		constexpr std::string_view store_cache[]{ ".wb", ".cg", ".cs", ".wt", "" };
		constexpr std::string_view noncoherent[]{ ".nc", "" };
		constexpr std::string_view level1[]{ ".L1::evict_normal", ".L1::evict_unchanged",
		    ".L1::evict_first", ".L1::evict_last", ".L1::no_allocate", "" };
		constexpr std::string_view level2[]{
		    ".L2::evict_normal", ".L2::evict_first", ".L2::evict_last", "" };
		constexpr std::string_view policies[]{ ".L2::cache_hint", "" };
		constexpr std::string_view sizes[]{ ".L2::64B", ".L2::128B", ".L2::256B", "" };
		constexpr std::string_view vectors[]{ ".v2", ".v4", ".v8", "" };
		constexpr std::string_view classes[]{ ".b", ".u", ".s", ".f" };

		// Each optional slot ends in the empty spelling. Consume in memory_mnemonic order.
		std::string_view consume( std::string_view& rest, choices values )
		{
			for ( const auto value : values )
			{
				if ( rest.starts_with( value ) )
				{
					rest.remove_prefix( value.size() );
					return value;
				}
			}
			return {};
		}

		struct memory_access
		{
			std::string_view base, order, scope, space, cache, nc, l1, l2, policy, size,
			    vector, kind, width, proxy;

			void write_opcode( std::string& opcode ) const
			{
				opcode = base;
				for ( const auto part : { order, scope, space, cache, nc, l1, l2,
				          policy, size, vector, kind, width, proxy } )
				{
					opcode += part;
				}
			}

			void write_module( std::string& text, std::string_view opcode ) const
			{
				text = ".version 9.5\n.target sm_120\n.address_size 64\n"
				       ".visible .entry probe() { .reg .b64 %address, %policy; "
				       ".reg ";
				text += kind;
				text += width;
				text += " %r<";
				const char count = vector.empty() ? '1' : vector.back();
				text += count;
				text += ">; ";
				text += opcode;
				text += base == "st" ? " [%address], " : " ";
				if ( vector.empty() )
				{
					text += "%r0";
				}
				else
				{
					text += "{%r0";
					for ( char lane = '1'; lane < count; ++lane )
					{
						text += ", %r";
						text += lane;
					}
					text += '}';
				}
				if ( base == "ld" )
				{
					text += ", [%address]";
				}
				if ( !policy.empty() )
				{
					text += ", %policy";
				}
				text += "; }";
			}
		};

		template <typename Visit> void neighbors( std::string_view name, Visit visit )
		{
			const bool store = name.starts_with( "st." );
			if ( !store && !name.starts_with( "ld." ) )
			{
				return;
			}
			const choices orders
			    = store ? choices( store_orders ) : choices( load_orders );
			const choices cache
			    = store ? choices( store_cache ) : choices( load_cache );
			auto rest = name.substr( 2 );
			memory_access access{ .base = name.substr( 0, 2 ),
			    .order = consume( rest, orders ),
			    .scope = consume( rest, scopes ),
			    .space = consume( rest, spaces ),
			    .cache = consume( rest, cache ),
			    .nc = consume( rest, noncoherent ),
			    .l1 = consume( rest, level1 ),
			    .l2 = consume( rest, level2 ),
			    .policy = consume( rest, policies ),
			    .size = consume( rest, sizes ),
			    .vector = consume( rest, vectors ),
			    .kind = consume( rest, classes ),
			    .width = rest.substr( 0, rest.find( '.' ) ) };
			access.proxy = rest.substr( access.width.size() );
			const bool floating = access.width == "32" || access.width == "64";
			if ( access.kind.empty()
			    || ( !access.proxy.empty() && access.proxy != ".proxy::readonly" )
			    || ( !floating && access.width != "8" && access.width != "16"
			        && access.width != "128" ) )
			{
				return;
			}

			const auto vary = [ & ]( std::string_view& slot, choices values )
			{
				const auto original = slot;
				for ( const auto value : values )
				{
					if ( value != original )
					{
						slot = value;
						visit( access );
					}
				}
				slot = original;
			};
			vary( access.order, orders );
			vary( access.scope, scopes );
			vary( access.cache, cache );
			vary( access.nc, noncoherent );
			vary( access.l1, level1 );
			vary( access.l2, level2 );
			vary( access.size, sizes );
			if ( access.width != "128" )
			{
				vary( access.kind, choices( classes ).first( floating ? 4 : 3 ) );
			}
		}
	}

	std::expected<spelling_inventory, std::string> probed_spellings(
	    std::span<const probe_module> shards )
	{
		spelling_inventory inventory;
		for ( const auto& shard : shards )
		{
			const auto text = generate_module( shard.forms );
			const auto module = ptx::parse_module( text );
			if ( !module )
			{
				return std::unexpected(
				    shard.stem + ": " + module.error().message );
			}
			auto& names = shard.doc_derived ? inventory.compile_only : inventory.gpu;
			// Module declarations of a form may add helper kernels between probes.
			auto item = shard.forms.begin();
			std::size_t first = 0;
			for ( std::size_t index = 0; index < module->entries.size(); ++index )
			{
				const auto& entry = module->entries[ index ];
				if ( entry.kind != ptx::entry_kind::kernel
				    || item == shard.forms.end() || item->name != entry.name )
				{
					continue;
				}
				const auto opcodes = statement_opcodes( item->instruction );
				// A call probe can name a transfer in its staging code or in its callee.
				const auto collect = [ & ]( const ptx::entry& scope )
				{
					for ( const auto& instruction : scope.instructions )
					{
						const auto span = instruction.opcode_span;
						const auto opcode = std::string_view( text ).substr(
						    span.offset, span.length );
						if ( opcode == item->spelling
						    || ( scope.kind == ptx::entry_kind::kernel
						        && std::ranges::binary_search(
						            opcodes, opcode ) ) )
						{
							names.push_back(
							    canonical( instruction, opcode ) );
						}
					}
				};
				// Private declarations immediately precede their probe, after shared declarations.
				if ( first != index && !item->module_declarations.empty() )
				{
					const auto start = text.rfind(
					    item->module_declarations, entry.name_span.offset );
					for ( auto helper = first; helper < index; ++helper )
					{
						const auto& scope = module->entries[ helper ];
						if ( scope.kind == ptx::entry_kind::function
						    && scope.name_span.offset >= start
						    && scope.name_span.offset - start
						        < item->module_declarations.size() )
						{
							collect( scope );
						}
					}
				}
				collect( entry );
				first = index + 1;
				++item;
			}
			if ( item != shard.forms.end() )
			{
				return std::unexpected(
				    shard.stem + ": missing kernel " + item->name );
			}
		}
		sort_unique( inventory.gpu );
		sort_unique( inventory.compile_only );
		std::erase_if( inventory.compile_only, [ & ]( const auto& name )
		    { return std::ranges::binary_search( inventory.gpu, name ); } );
		return inventory;
	}

	std::vector<std::string> unprobed_memory_neighbors( const spelling_inventory& inventory )
	{
		std::unordered_set<std::string_view> probed;
		probed.reserve( inventory.gpu.size() + inventory.compile_only.size() );
		probed.insert( inventory.gpu.begin(), inventory.gpu.end() );
		probed.insert( inventory.compile_only.begin(), inventory.compile_only.end() );
		std::unordered_set<std::string> checked;
		std::vector<std::string> missing;
		std::string opcode, text;
		for ( const auto name : probed )
		{
			neighbors( name,
			    [ & ]( const memory_access& access )
			    {
				    access.write_opcode( opcode );
				    if ( probed.contains( opcode )
				        || !checked.insert( opcode ).second )
				    {
					    return;
				    }
				    access.write_module( text, opcode );
				    const auto module = ptx::parse_module( text );
				    if ( module && ptx::lift( *module ) )
				    {
					    auto spelling = canonical(
					        module->entries.front().instructions.front(),
					        opcode );
					    if ( !probed.contains( spelling ) )
					    {
						    missing.push_back( std::move( spelling ) );
					    }
				    }
			    } );
		}
		sort_unique( missing );
		return missing;
	}

	int print_inventory( std::ostream& output, std::ostream& errors )
	{
		const auto inventory = probed_spellings( probe_modules( forms() ) );
		if ( !inventory )
		{
			errors << inventory.error() << '\n';
			return 1;
		}
		output << "gpu: " << inventory->gpu.size()
		       << "\ncompile-only: " << inventory->compile_only.size()
		       << "\ntotal: " << inventory->gpu.size() + inventory->compile_only.size()
		       << '\n';
		using totals = std::array<std::size_t, 2>;
		std::array<totals, std::size( group_names )> groups{};
		std::array<std::size_t, std::size( window_names )> windows{};
		std::map<std::string_view, totals> counts;
		const auto count = [ & ]( const auto& names, std::size_t column )
		{
			for ( const std::string_view name : names )
			{
				const auto base = name.substr( 0, name.find( '.' ) );
				++counts[ base ][ column ];
				const auto category = classify( name, base );
				++groups[ std::to_underlying( category ) ][ column ];
				if ( category == group::memory )
				{
					++windows[ std::to_underlying( window_of( name, base ) ) ];
				}
			}
		};
		count( inventory->gpu, 0 );
		count( inventory->compile_only, 1 );
		const bool classified = groups.back() == totals{};
		for ( std::size_t index = 0; index < groups.size(); ++index )
		{
			if ( index == std::to_underlying( group::unclassified ) && classified )
			{
				continue;
			}
			const auto [ gpu, compile_only ] = groups[ index ];
			output << "group " << group_names[ index ] << ": " << gpu + compile_only
			       << ' ' << gpu << ' ' << compile_only << '\n';
		}
		for ( std::size_t index = 0; index < windows.size(); ++index )
		{
			output << "memory " << window_names[ index ] << ": " << windows[ index ]
			       << '\n';
		}
		for ( const auto& [ base, values ] : counts )
		{
			output << base << ": " << values[ 0 ] << ' ' << values[ 1 ] << '\n';
		}
		const auto missing = unprobed_memory_neighbors( *inventory );
		for ( const auto& name : missing )
		{
			output << "unprobed: " << name << '\n';
		}
		return classified && missing.empty() && output ? 0 : 1;
	}
}
