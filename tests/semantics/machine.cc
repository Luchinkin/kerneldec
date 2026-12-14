#include "machine.hh"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>

namespace kerneldec::semantics
{
	namespace
	{
		enum class group
		{
			none,
			alternate,
			mixed,
			packed,
			warpgroup,
			commit,
			multicast,
			fabric,
			tensor_multiply,
			tensor_allocate,
			tensor_permit,
			tensor_copy,
			tensor_shift,
			tensor_load,
			tensor_store,
			matrix_multiply,
			matrix_load,
			matrix_store,
			convert,
			redux,
			texture,
			multicast_reduce,
			multicast_store,
			fabric_atomic,
			bulk_copy,
			bulk_reduce,
			bulk_load,
			bulk_store,
			cache,
			compress,
			decompress
		};

		group select_group( std::string_view opcode ) noexcept
		{
			const auto base = opcode.substr( 0, opcode.find( '.' ) );
			if ( base == "add" || base == "sub" || base == "mul" || base == "fma" )
			{
				if ( opcode.contains( ".e4m3x4." )
				    || opcode.contains( ".e5m2x4." ) )
				{
					return group::alternate;
				}
				if ( opcode.contains( ".f32x2." ) || opcode.contains( ".f16x2." )
				    || opcode.contains( ".bf16x2." ) )
				{
					return group::mixed;
				}
			}
			if ( base == "set"
			    && ( opcode.ends_with( ".u8x4" ) || opcode.ends_with( ".s8x4" )
			        || opcode.ends_with( ".u16x2" ) || opcode.ends_with( ".s16x2" ) ) )
			{
				return group::packed;
			}
			if ( opcode.starts_with( "wgmma.mma_async." )
			    || opcode == "wgmma.fence.sync.aligned"
			    || opcode == "wgmma.commit_group.sync.aligned"
			    || opcode == "wgmma.wait_group.sync.aligned" )
			{
				return group::warpgroup;
			}
			if ( opcode.starts_with( "tcgen05.commit." ) )
			{
				return group::commit;
			}
			if ( opcode.starts_with( "multimem.ld_reduce." ) )
			{
				return group::multicast;
			}
			if ( opcode == "fabric.submit.commit_group" )
			{
				return group::fabric;
			}
			// Only compile-only and legacy manifests enter this check. These
			// mappings describe their forms, not every lowering of the PTX base.
			if ( opcode.starts_with( "cp.async.bulk.tensor." ) )
			{
				return opcode.contains( ".global.shared::cta." ) ? group::bulk_store
				                                                 : group::bulk_load;
			}
			struct mapping
			{
				std::string_view prefix;
				group kind;
			};
			static constexpr mapping prefixes[]{
			    { "tcgen05.mma.", group::tensor_multiply },
			    { "tcgen05.alloc.", group::tensor_allocate },
			    { "tcgen05.dealloc.", group::tensor_allocate },
			    { "tcgen05.relinquish_alloc_permit.", group::tensor_permit },
			    { "tcgen05.cp.", group::tensor_copy },
			    { "tcgen05.shift.", group::tensor_shift },
			    { "tcgen05.ld.", group::tensor_load },
			    { "tcgen05.st.", group::tensor_store },
			    { "mma.sp::ordered_metadata.", group::matrix_multiply },
			    { "ldmatrix.sync.aligned.m16n16.", group::matrix_load },
			    { "stmatrix.sync.aligned.m16n8.", group::matrix_store },
			    { "cvt.", group::convert },
			    { "redux.sync.", group::redux },
			    { "tex.", group::texture },
			    { "multimem.red.", group::multicast_reduce },
			    { "multimem.st.", group::multicast_store },
			    { "multimem.cp.reduce.", group::bulk_reduce },
			    { "multimem.cp.async.", group::bulk_copy },
			    { "fabric.try_pullred.", group::multicast },
			    { "fabric.try_atom.", group::fabric_atomic },
			    { "fabric.try_red.", group::bulk_reduce },
			    { "fabric.try_get.async.tensor.", group::bulk_load },
			    { "fabric.try_put.async.tensor.", group::bulk_store },
			    { "fabric.try_get.async.", group::bulk_copy },
			    { "fabric.try_put.async.", group::bulk_copy },
			    { "applypriority.async.bulk.", group::cache },
			    { "cp.async.bulk.prefetch.", group::cache },
			    { "cp.async.bulk.", group::bulk_copy },
			    { "cp.reduce.async.bulk.", group::bulk_reduce },
			    { "spcompress.", group::compress },
			    { "spdecompress.", group::decompress },
			};
			for ( const auto& [ prefix, kind ] : prefixes )
			{
				if ( opcode.starts_with( prefix ) )
				{
					return kind;
				}
			}
			return group::none;
		}

		group machine_group( std::string_view base )
		{
			if ( base == "QADD4" || base == "QMUL4" || base == "QFMA4" )
			{
				return group::alternate;
			}
			if ( base == "FHADD2" || base == "FHMUL2" || base == "FHFMA2"
			    || base == "HMUL2" )
			{
				return group::mixed;
			}
			if ( base == "VISET" )
			{
				return group::packed;
			}
			if ( base == "HGMMA" || base == "QGMMA" || base == "BGMMA"
			    || base == "IGMMA" || base == "WARPGROUP" )
			{
				return group::warpgroup;
			}
			if ( base == "UTCBAR" )
			{
				return group::commit;
			}
			if ( base == "LDGMC" )
			{
				return group::multicast;
			}
			struct mapping
			{
				std::string_view mnemonic;
				group kind;
			};
			static constexpr mapping instructions[]{
			    { "UTMACMDFLUSH", group::fabric },
			    { "UTCHMMA", group::tensor_multiply },
			    { "UTCQMMA", group::tensor_multiply },
			    { "UTCOMMA", group::tensor_multiply },
			    { "UTCIMMA", group::tensor_multiply },
			    { "UTCATOMSWS", group::tensor_allocate },
			    { "UVIRTCOUNT", group::tensor_permit },
			    { "UTCCP", group::tensor_copy },
			    { "UTCSHIFT", group::tensor_shift },
			    { "LDTM", group::tensor_load },
			    { "STTM", group::tensor_store },
			    { "OMMA", group::matrix_multiply },
			    { "LDSM", group::matrix_load },
			    { "STSM", group::matrix_store },
			    { "F2FP", group::convert },
			    { "CREDUX", group::redux },
			    { "TLD", group::texture },
			    { "REDG", group::multicast_reduce },
			    { "UREDGR", group::multicast_reduce },
			    { "ST", group::multicast_store },
			    { "STG", group::multicast_store },
			    { "USTGR", group::multicast_store },
			    { "ATOMG", group::fabric_atomic },
			    { "UBLKCP", group::bulk_copy },
			    { "UBLKRED", group::bulk_reduce },
			    { "UTMAREDG", group::bulk_reduce },
			    { "UTMALDG", group::bulk_load },
			    { "UTMASTG", group::bulk_store },
			    { "UTMAL2CCTL", group::cache },
			    { "UBLKL2CCTL", group::cache },
			    { "UTMAPF", group::cache },
			    // CUDA 13.5 nvdisasm prints these opcode IDs rather than names.
			    { "__HIR0X1C0", group::compress },
			    { "__HIR0X1D0", group::decompress },
			};
			for ( const auto& [ mnemonic, kind ] : instructions )
			{
				if ( base == mnemonic )
				{
					return kind;
				}
			}
			return group::none;
		}

		using signatures = std::set<std::string, std::less<>>;
		struct comparison
		{
			signatures original;
			signatures recompiled;
			bool requires_multiply{};
			bool requires_control{};

			bool matches() const
			{
				if ( original.empty() || original != recompiled )
				{
					return false;
				}
				// Standalone commit_group can emit a dummy HGMMA as well as
				// WARPGROUP. Keep both, but only require a multiply for mma_async.
				const auto control = []( const std::string& opcode )
				{
					return opcode.starts_with( "WARPGROUP." )
					    || opcode == "WARPGROUP";
				};
				return ( !requires_multiply
				           || !std::ranges::all_of( original, control ) )
				    && ( !requires_control
				        || std::ranges::any_of( original, control ) );
			}
		};
		using probe = std::map<group, comparison>;
		using probes = std::map<std::string, probe, std::less<>>;

		std::string_view token( std::string_view& line )
		{
			constexpr std::string_view space = " \t\r";
			const auto start = line.find_first_not_of( space );
			if ( start == std::string_view::npos )
			{
				return {};
			}
			line.remove_prefix( start );
			const auto word = line.substr( 0, line.find_first_of( space ) );
			line.remove_prefix( word.size() );
			return word;
		}

		void record( signatures& result, std::string_view opcode, std::string_view operands,
		    group selected )
		{
			// FP4 and padded FP4 share the same opcode. Keep source selectors in
			// operand order, but not registers, reuse flags or predicate allocation.
			if ( selected == group::alternate && operands.contains( ".N" ) )
			{
				std::string signature( opcode );
				for ( auto pos = operands.find( ".N" );
				    pos != std::string_view::npos;
				    pos = operands.find( ".N", pos + 2 ) )
				{
					const auto selector = operands.substr( pos, 6 );
					if ( selector == ".N3210" || selector == ".N6420" )
					{
						signature += selector;
					}
				}
				result.insert( std::move( signature ) );
			}
			else if ( !result.contains( opcode ) )
			{
				result.emplace( opcode );
			}
		}

		bool collect( std::istream& input, probes& expected, signatures comparison::* side )
		{
			probe* current = nullptr;
			std::string buffer;
			while ( std::getline( input, buffer ) )
			{
				std::string_view line = buffer;
				const auto first = token( line );
				if ( first.starts_with( ".text." ) && first.ends_with( ':' ) )
				{
					const auto name = first.substr( 6, first.size() - 7 );
					const auto found = expected.find( name );
					current
					    = found == expected.end() ? nullptr : &found->second;
					continue;
				}
				if ( first == ".section" )
				{
					current = nullptr;
				}
				if ( !current || !first.starts_with( "/*" )
				    || !first.ends_with( "*/" ) )
				{
					continue;
				}
				const auto end = line.find( ';' );
				if ( end == std::string_view::npos )
				{
					continue;
				}
				line = line.substr( 0, end );
				auto opcode = token( line );
				if ( opcode.starts_with( '@' ) )
				{
					opcode = token( line );
				}
				const auto selected
				    = machine_group( opcode.substr( 0, opcode.find( '.' ) ) );
				if ( const auto found = current->find( selected );
				    found != current->end() )
				{
					record( found->second.*side, opcode, line, selected );
				}
			}
			return input.eof() && !input.bad();
		}
	}

	bool machine_opcode( std::string_view opcode ) noexcept
	{
		return select_group( opcode ) != group::none;
	}

	std::optional<std::size_t> compare_machine( std::istream& entries, std::istream& original,
	    std::istream& recompiled, std::ostream& diagnostics )
	{
		probes expected;
		std::string line;
		std::size_t number = 0;
		while ( std::getline( entries, line ) )
		{
			++number;
			if ( line.ends_with( '\r' ) )
			{
				line.pop_back();
			}
			const auto space = line.find( ' ' );
			if ( space == 0 || space == std::string::npos || space + 1 == line.size()
			    || line.find( ' ', space + 1 ) != std::string::npos
			    || line.find_first_of( "\t\r;" ) != std::string::npos )
			{
				diagnostics << "invalid machine manifest line " << number << '\n';
				return std::nullopt;
			}
			const auto opcode = std::string_view( line ).substr( space + 1 );
			const auto selected = select_group( opcode );
			if ( selected != group::none )
			{
				auto& pair = expected[ line.substr( 0, space ) ][ selected ];
				if ( selected == group::warpgroup )
				{
					const bool multiply
					    = opcode.starts_with( "wgmma.mma_async." );
					pair.requires_multiply |= multiply;
					pair.requires_control |= !multiply;
				}
			}
		}
		if ( !number || !entries.eof() || entries.bad() )
		{
			diagnostics << "empty or unreadable machine manifest\n";
			return std::nullopt;
		}
		if ( expected.empty() )
		{
			return 0;
		}
		if ( !collect( original, expected, &comparison::original )
		    || !collect( recompiled, expected, &comparison::recompiled ) )
		{
			diagnostics << "failed to read machine disassembly\n";
			return std::nullopt;
		}
		for ( const auto& [ name, groups ] : expected )
		{
			for ( const auto& [ selected, pair ] : groups )
			{
				if ( !pair.matches() )
				{
					diagnostics << name
					            << ": missing or changed machine instructions";
					const auto show = [ & ]( std::string_view label,
					                      const signatures& values )
					{
						diagnostics << "\n  " << label << ':';
						for ( const auto& value : values )
						{
							diagnostics << ' ' << value;
						}
					};
					show( "original", pair.original );
					show( "recompiled", pair.recompiled );
					diagnostics << '\n';
					return std::nullopt;
				}
			}
		}
		return expected.size();
	}

	int check_machine( const char* entries, const char* original, const char* recompiled )
	{
		std::ifstream manifest( entries ), before( original ), after( recompiled );
		if ( !manifest || !before || !after )
		{
			std::cerr << "cannot read " << entries << ", " << original << " or "
			          << recompiled << '\n';
			return 1;
		}
		const auto checked = compare_machine( manifest, before, after, std::cerr );
		if ( !checked )
		{
			std::cerr << "machine check failed for " << entries << '\n';
			return 1;
		}
		std::cout << "machine kernel pairs checked: " << *checked << '\n';
		return 0;
	}
}
