// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100+,
// sm_107f for the tensor forms, and CUDA Fabric Transport logical endpoints).
#include "families.hh"

#include <array>
#include <cstddef>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		// %a holds the endpoint; %raw_a/b/c/guard supply offset, counter, policy and map.
		constexpr std::string_view declarations
		    = "\t.shared .align 16 .b8 fabric_smem[512];\n"
		      "\t.shared .align 8 .b64 fabric_bar;\n";

		struct tensor_shape
		{
			unsigned dimensions{};
			bool attribute{};
			bool narrow{};
		};

		void setup_tensor( std::ostream& out, tensor_shape shape )
		{
			for ( unsigned index = 0; index < shape.dimensions; ++index )
			{
				if ( !shape.attribute )
				{
					out << "\tld.global.s32 %ms" << index << ", [%in+"
					    << 4 * index << "];\n";
					continue;
				}
				// Attribute overrides require zero start coordinates (9.7.10.28.5.2.2).
				out << "\tmov.s32 %ms" << index << ", 0;\n"
				    << ( shape.narrow ? "\tld.global.b8 %mb"
				                      : "\tld.global.u8 %mh" )
				    << index << ", [%in+" << index << "];\n";
				if ( index != 0 )
				{
					out << "\tld.global.b32 %mr" << index << ", [%in+"
					    << 4 * index << "];\n";
				}
			}
			if ( shape.attribute && shape.dimensions > 1 )
			{
				out << "\tld.global.b16 %mh5, [%in+10];\n";
			}
		}

		constexpr std::string_view bytes
		    = ".mbarrier::complete_tx::bytes.mbarrier::report::fabric";
		constexpr std::string_view chunks
		    = ".mbarrier::complete_tx::16B.mbarrier::report::fabric";

		form doc_form( std::string spelling, std::string_view operands, unsigned target,
		    char variant = {}, tensor_shape shape = {} )
		{
			form item;
			item.instruction.reserve( spelling.size() + operands.size() + 2 );
			item.instruction = spelling;
			if ( !operands.empty() )
			{
				item.instruction += ' ';
				item.instruction += operands;
			}
			item.instruction += ';';
			item.spelling = std::move( spelling );
			item.type = make_scalar( 'u', 32 );
			item.destination_bits = 32;
			if ( operands.contains( "[fabric_bar]" ) )
			{
				item.declarations = declarations;
			}
			if ( shape.dimensions != 0 )
			{
				item.declarations += "\t.reg .s32 %ms<5>;\n";
				if ( shape.attribute )
				{
					item.declarations += shape.narrow ? "\t.reg .b8 %mb<5>;\n"
					                                  : "\t.reg .b16 %mh<5>;\n";
					if ( shape.dimensions > 1 )
					{
						item.declarations += "\t.reg .b32 %mr<5>;\n"
						                     "\t.reg .b16 %mh5;\n";
					}
				}
			}
			else if ( operands.contains( "%mh0" ) )
			{
				item.declarations += "\t.reg .b16 %mh0;\n";
			}
			item.target = target;
			item.target_variant = variant;
			item.doc_derived = true;
			item.body = [ shape ]( const form& self, std::ostream& out )
			{
				if ( shape.dimensions != 0 )
				{
					setup_tensor( out, shape );
				}
				else if ( self.instruction.contains( "%mh0" ) )
				{
					out << "\tld.global.b16 %mh0, [%in];\n";
				}
				if ( self.instruction.contains( "%memory" ) )
				{
					out << "\tmov.u64 %memory, fabric_smem;\n";
				}
				if ( self.instruction.contains( "%temp" ) )
				{
					out << "\tmov.u32 %temp, fabric_smem;\n";
				}
				write_dispatch( out, self.instruction );
				out << "done:\n";
			};
			return item;
		}

		std::string shared( std::size_t rotation, std::size_t offset = 0 )
		{
			const auto suffix
			    = offset == 0 ? std::string() : "+" + std::to_string( offset );
			switch ( rotation % 3 )
			{
			case 0:
				return "[fabric_smem" + suffix + "]";
			case 1:
				return "[%memory" + suffix + "]";
			default:
				return "[%temp" + suffix + "]";
			}
		}

		std::string optional_policy( bool hinted )
		{
			return hinted ? ", %raw_c" : "";
		}

		struct reduction
		{
			std::string_view operation;
			std::vector<std::string_view> types;
		};

		void add_transfers( std::vector<form>& result )
		{
			std::size_t rotation = 0;
			const std::vector<reduction> reductions{ { "and", { "b32", "b64" } },
			    { "xor", { "b32", "b64" } }, { "or", { "b32", "b64" } },
			    { "min", { "u32", "s32", "u64", "s64", "f16", "bf16" } },
			    { "max", { "u32", "s32", "u64", "s64", "f16", "bf16" } },
			    { "add", { "u32", "u64", "f16", "bf16", "f32", "f64" } } };
			const std::vector<reduction> atoms{ { "and", { "b32", "b64" } },
			    { "xor", { "b32", "b64" } }, { "or", { "b32", "b64" } },
			    { "exch", { "b32", "b64", "b128" } },
			    { "cas", { "b32", "b64", "b128" } },
			    { "min", { "u32", "u64", "f16x2", "bf16x2" } },
			    { "max", { "u32", "u64", "f16x2", "bf16x2" } },
			    { "add", { "u32", "u64", "f16x2", "bf16x2", "f32", "f64" } } };
			for ( const bool hinted : { false, true } )
			{
				const std::string hint = hinted ? ".L2::cache_hint" : "";
				result.push_back( doc_form( "fabric.try_get.async.shared::cta"
				        + std::string( bytes ) + hint + ".relaxed.sys.b128",
				    shared( rotation++ ) + ", [%a, %raw_a], 256, [fabric_bar]"
				        + optional_policy( hinted ),
				    100 ) );
				for ( const bool multimem : { false, true } )
				{
					const std::string prefix
					    = std::string( "fabric.try_put.async" )
					    + ( multimem ? ".multimem" : "" ) + ".shared::cta"
					    + std::string( chunks );
					result.push_back( doc_form(
					    prefix + hint + ".relaxed.sys.b128",
					    "[%a, %raw_a], " + shared( rotation++ )
					        + ", 256, [fabric_bar]" + optional_policy( hinted ),
					    100 ) );
					result.push_back(
					    doc_form( prefix + hint + ".cp_mask.relaxed.sys.b128",
					        "[%a, %raw_a], " + shared( rotation++ )
					            + ", 256, [fabric_bar], %mh0"
					            + optional_policy( hinted ),
					        100 ) );
					result.push_back( doc_form(
					    prefix + ".counted::bytes" + hint + ".relaxed.sys.b128",
					    "[%a, %raw_a, %raw_b], " + shared( rotation++ )
					        + ", %b, [fabric_bar]" + optional_policy( hinted ),
					    100 ) );
					for ( const bool counted : { false, true } )
					{
						for ( const auto& entry : reductions )
						{
							for ( const auto type : entry.types )
							{
								result.push_back( doc_form(
								    std::string(
								        "fabric.try_red.async" )
								        + ( multimem ? ".multimem"
								                     : "" )
								        + ".shared::cta"
								        + std::string( chunks )
								        + ( counted
								                ? ".counted::bytes"
								                : "" )
								        + hint + ".relaxed.sys."
								        + std::string(
								            entry.operation )
								        + "." + std::string( type ),
								    ( counted ? "[%a, %raw_a, "
								                "%raw_b], "
								              : "[%a, %raw_a], " )
								        + shared( rotation++ )
								        + ", 256, [fabric_bar]"
								        + optional_policy( hinted ),
								    100 ) );
							}
						}
					}
				}
				for ( const auto& entry : atoms )
				{
					for ( const auto type : entry.types )
					{
						result.push_back(
						    doc_form( "fabric.try_atom.async.shared::cta"
						            + std::string( chunks ) + hint
						            + ".relaxed.sys."
						            + std::string( entry.operation ) + "."
						            + std::string( type ),
						        "[%a, %raw_a], " + shared( rotation ) + ", "
						            + shared( rotation + 1, 32 )
						            + ", [fabric_bar]"
						            + optional_policy( hinted ),
						        100 ) );
						++rotation;
					}
				}
			}
			// try_pullred: sm_100f is the earliest target for .add.acc::* and fp8 min/max.
			const std::vector<
			    std::pair<std::string_view, std::vector<std::string_view>>>
			    pulls{ { "and", { "b32", "b64" } }, { "xor", { "b32", "b64" } },
			        { "or", { "b32", "b64" } },
			        { "min",
			            { "u32", "s32", "u64", "s64", "bf16", "f16", "e4m3", "e5m2" } },
			        { "max",
			            { "u32", "s32", "u64", "s64", "bf16", "f16", "e4m3", "e5m2" } },
			        { "add", { "u32", "u64", "f16", "bf16", "f32" } },
			        { "add.acc::f16", { "e4m3", "e5m2" } },
			        { "add.acc::f32", { "f16", "bf16" } } };
			for ( const auto& [ operation, types ] : pulls )
			{
				for ( const auto type : types )
				{
					const bool specific = operation.starts_with( "add.acc" )
					    || type.starts_with( "e" );
					auto item = doc_form(
					    "fabric.try_pullred.async.multimem.shared::cta"
					        + std::string( bytes ) + ".relaxed.sys."
					        + std::string( operation ) + "."
					        + std::string( type ) + ".sync",
					    shared( rotation++ )
					        + ", [%a, %raw_a], 256, [fabric_bar], 0xFFFFFFFF",
					    100, specific ? 'f' : char{} );
					result.push_back( std::move( item ) );
				}
			}
			result.push_back( doc_form( "fabric.submit", {}, 100 ) );
			result.push_back(
			    doc_form( "fabric.submit.op_restrict::fetching", {}, 100 ) );
			result.push_back( doc_form( "fabric.submit.commit_group", {}, 100 ) );
			result.push_back( doc_form( "fabric.wait.sync_restrict::read", "0", 100 ) );
			result.push_back( doc_form( "fabric.wait.sync_restrict::read", "3", 100 ) );
			result.push_back( doc_form( "fabric.wait.sync_restrict::reads", {}, 100 ) );
		}

		// `[map, endpoint, offset{, counter}{, override}, {coordinates}]`; `narrow` sizes are
		// `.b8` registers.
		std::string tensor( tensor_shape shape, bool counted )
		{
			const auto [ dimensions, attribute, narrow ] = shape;
			const auto list = [ & ]( std::string_view bank, unsigned count )
			{
				std::string text = "{";
				for ( unsigned index = 0; index < count; ++index )
				{
					text += ( index == 0 ? "" : ", " ) + std::string( bank )
					    + std::to_string( bank == "%mr" ? index + 1 : index );
				}
				return text + "}";
			};
			std::string text = "[%raw_guard, %a, %raw_a";
			text += counted ? ", %raw_b" : "";
			if ( attribute )
			{
				text += ", " + list( narrow ? "%mb" : "%mh", dimensions );
				if ( dimensions > 1 )
				{
					text += ", " + list( "%mr", dimensions - 1 ) + ", %mh5";
				}
			}
			return text + ", " + list( "%ms", dimensions ) + "]";
		}

		// PTX 9.7.11.5.8-9: put and reduce share all qualifiers and operands. The
		// tensor map supplies the reduction element type; only the operation is explicit.
		void add_tensor_stores( std::vector<form>& result, tensor_shape shape,
		    const std::string& mode, const std::string& suffix, bool hinted,
		    std::size_t& rotation )
		{
			constexpr std::array<std::string_view, 6> reductions{
			    ".and", ".xor", ".or", ".add", ".min", ".max" };
			for ( const bool counted : { false, true } )
			{
				const auto handle = tensor( shape, counted ) + ", ";
				const auto tail = ", 256, [fabric_bar]" + optional_policy( hinted );
				for ( const bool multimem : { false, true } )
				{
					const auto qualifiers = ( multimem ? ".multimem" : "" )
					    + mode + ( counted ? ".counted::bytes" : "" ) + suffix;
					const auto operands = handle + shared( rotation++ ) + tail;
					result.push_back( doc_form(
					    "fabric.try_put.async.tensor" + qualifiers + ".b128",
					    operands, 107, 'f', shape ) );
					const auto prefix
					    = "fabric.try_red.async.tensor" + qualifiers;
					for ( const auto reduction : reductions )
					{
						result.push_back(
						    doc_form( prefix + std::string( reduction ),
						        operands, 107, 'f', shape ) );
					}
				}
			}
		}

		void add_tensors( std::vector<form>& result )
		{
			std::size_t rotation = 0;
			for ( unsigned dimensions = 1; dimensions <= 5; ++dimensions )
			{
				const auto dim
				    = "." + std::to_string( dimensions ) + "d.shared::cta";
				const auto override_name = dimensions == 1
				    ? ".override::global_dim"
				    : ".override::global_dim_stride";
				for ( const bool tile : { false, true } )
				{
					const auto mode = dim + ( tile ? ".tile" : "" );
					for ( const bool hinted : { false, true } )
					{
						for ( const bool attribute : { false, true } )
						{
							const tensor_shape shape{
							    dimensions, attribute, false };
							const auto suffix
							    = std::string(
							          hinted ? ".L2::cache_hint" : "" )
							    + ".override::global_address"
							    + ( attribute ? override_name : "" )
							    + ".relaxed.sys";
							result.push_back(
							    doc_form( "fabric.try_get.async.tensor"
							            + mode + std::string( bytes )
							            + suffix + ".b128",
							        shared( rotation++ ) + ", "
							            + tensor( shape, false )
							            + ", [fabric_bar]"
							            + optional_policy( hinted ),
							        107, 'f', shape ) );
							add_tensor_stores( result, shape,
							    mode + std::string( chunks ), suffix,
							    hinted, rotation );
						}
					}
				}
			}
			constexpr tensor_shape get{ 2, true, true };
			constexpr tensor_shape put{ 1, true, true };
			constexpr tensor_shape red{ 5, true, true };
			result.push_back( doc_form(
			    "fabric.try_get.async.tensor.2d.shared::cta.tile" + std::string( bytes )
			        + ".override::global_address.override::global_dim_stride.relaxed."
			          "sys.b128",
			    "[fabric_smem], " + tensor( get, false ) + ", [fabric_bar]", 107, 'f',
			    get ) );
			result.push_back( doc_form(
			    "fabric.try_put.async.tensor.1d.shared::cta.tile"
			        + std::string( chunks )
			        + ".override::global_address.override::global_dim.relaxed.sys.b128",
			    tensor( put, false ) + ", [fabric_smem], 256, [fabric_bar]", 107, 'f',
			    put ) );
			result.push_back(
			    doc_form( "fabric.try_red.async.tensor.multimem.5d.shared::cta.tile"
			            + std::string( chunks )
			            + ".counted::bytes.L2::cache_hint.override::global_address"
			              ".override::global_dim_stride.relaxed.sys.add",
			        tensor( red, true ) + ", [fabric_smem], 256, [fabric_bar], %raw_c",
			        107, 'f', red ) );
		}
	}

	std::vector<form> fabric_forms()
	{
		std::vector<form> result;
		result.reserve( 1454 + 4 ); // Additional wait count and three .b8 overrides.
		add_transfers( result );
		add_tensors( result );
		return result;
	}
}
