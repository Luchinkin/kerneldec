#include "semantics/forms/bulk.hh"
#include "semantics/probes.hh"

#include <cuda.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace
{
	class driver_library
	{
	public:
		driver_library()
		{
#ifdef _WIN32
			handle_ = LoadLibraryExW(
			    L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32 );
#else
			handle_ = dlopen( "libcuda.so.1", RTLD_NOW | RTLD_LOCAL );
#endif
		}

		~driver_library()
		{
			if ( handle_ )
			{
#ifdef _WIN32
				FreeLibrary( handle_ );
#else
				dlclose( handle_ );
#endif
			}
		}

		driver_library( const driver_library& ) = delete;
		driver_library& operator=( const driver_library& ) = delete;

		bool available() const noexcept
		{
			return handle_ != nullptr;
		}

		template <typename Function> Function load( const char* name ) const
		{
#ifdef _WIN32
			const auto address = GetProcAddress( handle_, name );
#else
			const auto address = dlsym( handle_, name );
#endif
			if ( !address )
			{
				throw std::runtime_error(
				    std::string( "CUDA driver is missing " ) + name );
			}
			return reinterpret_cast<Function>( address );
		}

	private:
#ifdef _WIN32
		HMODULE handle_{};
#else
		void* handle_{};
#endif
	};

	struct driver_api
	{
		driver_library library;
		decltype( &cuInit ) init{};
		decltype( &cuDeviceGetCount ) device_get_count{};
		decltype( &cuDeviceGet ) device_get{};
		decltype( &cuDeviceGetAttribute ) device_get_attribute{};
		decltype( &cuDeviceGetName ) device_get_name{};
		decltype( &cuGetErrorName ) get_error_name{};
		decltype( &cuGetErrorString ) get_error_string{};
		decltype( &cuDevicePrimaryCtxRetain ) context_retain{};
		decltype( &cuDevicePrimaryCtxRelease ) context_release{};
		decltype( &cuCtxGetCurrent ) context_get_current{};
		decltype( &cuCtxSetCurrent ) context_set_current{};
		decltype( &cuCtxSynchronize ) context_synchronize{};
		decltype( &cuModuleLoad ) module_load{};
		decltype( &cuModuleUnload ) module_unload{};
		decltype( &cuModuleGetFunction ) module_get_function{};
		decltype( &cuModuleGetGlobal ) module_get_global{};
		decltype( &cuMemAlloc ) memory_allocate{};
		decltype( &cuMemFree ) memory_free{};
		decltype( &cuMemcpyHtoD ) copy_to_device{};
		decltype( &cuMemcpyDtoH ) copy_to_host{};
		decltype( &cuLaunchKernel ) launch_kernel{};
		decltype( &cuLaunchKernelEx ) launch_kernel_ex{};
		decltype( &cuArray3DCreate ) array_create{};
		decltype( &cuArrayDestroy ) array_destroy{};
		decltype( &cuMipmappedArrayCreate ) mipmapped_array_create{};
		decltype( &cuMipmappedArrayGetLevel ) mipmapped_array_level{};
		decltype( &cuMipmappedArrayDestroy ) mipmapped_array_destroy{};
		decltype( &cuMemcpy3D ) copy_3d{};
		decltype( &cuTexObjectCreate ) texture_create{};
		decltype( &cuTensorMapEncodeTiled ) tensor_map_encode_tiled{};
		decltype( &cuTensorMapEncodeIm2col ) tensor_map_encode_im2col{};
		decltype( &cuTensorMapEncodeIm2colWide ) tensor_map_encode_im2col_wide{};
		decltype( &cuTexObjectDestroy ) texture_destroy{};
		decltype( &cuSurfObjectCreate ) surface_create{};
		decltype( &cuSurfObjectDestroy ) surface_destroy{};
		decltype( &cuLinkCreate ) link_create{};
		decltype( &cuLinkAddFile ) link_add_file{};
		decltype( &cuLinkComplete ) link_complete{};
		decltype( &cuLinkDestroy ) link_destroy{};
		decltype( &cuModuleLoadData ) module_load_data{};

		driver_api()
		{
			if ( !library.available() )
			{
				return;
			}
			init = library.load<decltype( init )>( "cuInit" );
			device_get_count
			    = library.load<decltype( device_get_count )>( "cuDeviceGetCount" );
			device_get_attribute = library.load<decltype( device_get_attribute )>(
			    "cuDeviceGetAttribute" );
			device_get = library.load<decltype( device_get )>( "cuDeviceGet" );
			device_get_name
			    = library.load<decltype( device_get_name )>( "cuDeviceGetName" );
			get_error_name
			    = library.load<decltype( get_error_name )>( "cuGetErrorName" );
			get_error_string
			    = library.load<decltype( get_error_string )>( "cuGetErrorString" );
			context_retain = library.load<decltype( context_retain )>(
			    "cuDevicePrimaryCtxRetain" );
			context_release = library.load<decltype( context_release )>(
			    "cuDevicePrimaryCtxRelease_v2" );
			context_get_current
			    = library.load<decltype( context_get_current )>( "cuCtxGetCurrent" );
			context_set_current
			    = library.load<decltype( context_set_current )>( "cuCtxSetCurrent" );
			context_synchronize
			    = library.load<decltype( context_synchronize )>( "cuCtxSynchronize" );
			module_load = library.load<decltype( module_load )>( "cuModuleLoad" );
			module_unload = library.load<decltype( module_unload )>( "cuModuleUnload" );
			module_get_function = library.load<decltype( module_get_function )>(
			    "cuModuleGetFunction" );
			module_get_global
			    = library.load<decltype( module_get_global )>( "cuModuleGetGlobal_v2" );
			memory_allocate
			    = library.load<decltype( memory_allocate )>( "cuMemAlloc_v2" );
			memory_free = library.load<decltype( memory_free )>( "cuMemFree_v2" );
			copy_to_device
			    = library.load<decltype( copy_to_device )>( "cuMemcpyHtoD_v2" );
			copy_to_host = library.load<decltype( copy_to_host )>( "cuMemcpyDtoH_v2" );
			launch_kernel = library.load<decltype( launch_kernel )>( "cuLaunchKernel" );
			launch_kernel_ex
			    = library.load<decltype( launch_kernel_ex )>( "cuLaunchKernelEx" );
			array_create
			    = library.load<decltype( array_create )>( "cuArray3DCreate_v2" );
			array_destroy = library.load<decltype( array_destroy )>( "cuArrayDestroy" );
			mipmapped_array_create = library.load<decltype( mipmapped_array_create )>(
			    "cuMipmappedArrayCreate" );
			mipmapped_array_level = library.load<decltype( mipmapped_array_level )>(
			    "cuMipmappedArrayGetLevel" );
			mipmapped_array_destroy = library.load<decltype( mipmapped_array_destroy )>(
			    "cuMipmappedArrayDestroy" );
			copy_3d = library.load<decltype( copy_3d )>( "cuMemcpy3D_v2" );
			texture_create
			    = library.load<decltype( texture_create )>( "cuTexObjectCreate" );
			tensor_map_encode_tiled = library.load<decltype( tensor_map_encode_tiled )>(
			    "cuTensorMapEncodeTiled" );
			tensor_map_encode_im2col
			    = library.load<decltype( tensor_map_encode_im2col )>(
			        "cuTensorMapEncodeIm2col" );
			tensor_map_encode_im2col_wide
			    = library.load<decltype( tensor_map_encode_im2col_wide )>(
			        "cuTensorMapEncodeIm2colWide" );
			texture_destroy
			    = library.load<decltype( texture_destroy )>( "cuTexObjectDestroy" );
			surface_create
			    = library.load<decltype( surface_create )>( "cuSurfObjectCreate" );
			surface_destroy
			    = library.load<decltype( surface_destroy )>( "cuSurfObjectDestroy" );
			link_create = library.load<decltype( link_create )>( "cuLinkCreate_v2" );
			link_add_file
			    = library.load<decltype( link_add_file )>( "cuLinkAddFile_v2" );
			link_complete = library.load<decltype( link_complete )>( "cuLinkComplete" );
			link_destroy = library.load<decltype( link_destroy )>( "cuLinkDestroy" );
			module_load_data
			    = library.load<decltype( module_load_data )>( "cuModuleLoadData" );
		}

		std::string describe( CUresult result ) const
		{
			const char* name = nullptr;
			const char* message = nullptr;
			get_error_name( result, &name );
			get_error_string( result, &message );
			return std::string( name ? name : "unknown CUDA error" ) + " ("
			    + std::to_string( static_cast<int>( result ) )
			    + "): " + ( message ? message : "no description" );
		}

		void check( CUresult result, std::string_view operation ) const
		{
			if ( result != CUDA_SUCCESS )
			{
				throw std::runtime_error(
				    std::string( operation ) + ": " + describe( result ) );
			}
		}
	};

	class context
	{
	public:
		context( const driver_api& api, CUdevice device )
		    : api_( api )
		    , device_( device )
		{
			api_.check( api_.context_get_current( &previous_ ), "cuCtxGetCurrent" );
			CUcontext retained = nullptr;
			api_.check(
			    api_.context_retain( &retained, device_ ), "cuDevicePrimaryCtxRetain" );
			const auto result = api_.context_set_current( retained );
			if ( result != CUDA_SUCCESS )
			{
				api_.context_release( device_ );
				api_.check( result, "cuCtxSetCurrent" );
			}
		}

		~context()
		{
			api_.context_set_current( previous_ );
			api_.context_release( device_ );
		}

		context( const context& ) = delete;
		context& operator=( const context& ) = delete;

	private:
		const driver_api& api_;
		CUdevice device_;
		CUcontext previous_{};
	};

	class module
	{
	public:
		module( const driver_api& api, const char* path )
		    : api_( api )
		{
			api_.check( api_.module_load( &handle_, path ),
			    std::string( "cuModuleLoad " ) + path );
		}

		module( const driver_api& api, std::span<const char* const> paths )
		    : api_( api )
		{
			std::array<char, 8192> log{};
			std::array options{
			    CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
			std::array<void*, 2> values{ log.data(),
			    reinterpret_cast<void*>( static_cast<std::uintptr_t>( log.size() ) ) };
			CUlinkState state = nullptr;
			api_.check( api_.link_create( static_cast<unsigned>( options.size() ),
			                options.data(), values.data(), &state ),
			    "cuLinkCreate" );
			const auto checked = [ & ]( CUresult result, std::string operation )
			{
				if ( result != CUDA_SUCCESS )
				{
					api_.link_destroy( state );
					api_.check( result, operation + ": " + log.data() );
				}
			};
			for ( const auto* path : paths )
			{
				checked( api_.link_add_file(
				             state, CU_JIT_INPUT_PTX, path, 0, nullptr, nullptr ),
				    std::string( "cuLinkAddFile " ) + path );
			}
			void* image = nullptr;
			std::size_t size = 0;
			checked( api_.link_complete( state, &image, &size ), "cuLinkComplete" );
			checked( api_.module_load_data( &handle_, image ), "cuModuleLoadData" );
			api_.link_destroy( state );
		}

		~module()
		{
			api_.module_unload( handle_ );
		}
		module( const module& ) = delete;
		module& operator=( const module& ) = delete;

		void set_tensor_map( const CUtensorMap& map ) const
		{
			CUdeviceptr symbol{};
			std::size_t bytes{};
			api_.check( api_.module_get_global( &symbol, &bytes, handle_,
			                kerneldec::semantics::constant_tensor_map ),
			    "locate constant tensor map" );
			ASSERT_EQ( bytes, sizeof( map ) );
			api_.check( api_.copy_to_device( symbol, &map, bytes ),
			    "initialize constant tensor map" );
		}

		CUfunction entry( const char* name ) const
		{
			CUfunction function = nullptr;
			api_.check( api_.module_get_function( &function, handle_, name ),
			    std::string( "cuModuleGetFunction " ) + name );
			return function;
		}

	private:
		const driver_api& api_;
		CUmodule handle_{};
	};

	class allocation
	{
	public:
		allocation( const driver_api& api, std::size_t bytes )
		    : api_( api )
		{
			api_.check( api_.memory_allocate( &pointer_, bytes ), "cuMemAlloc" );
		}

		~allocation()
		{
			api_.memory_free( pointer_ );
		}
		allocation( const allocation& ) = delete;
		allocation& operator=( const allocation& ) = delete;
		CUdeviceptr pointer() const noexcept
		{
			return pointer_;
		}

	private:
		const driver_api& api_;
		CUdeviceptr pointer_{};
	};

	// Payload layout: tensor maps, scratch rows, then tensor-map slots.
	// Only the rows and slots are cleared between launches.
	class bulk_block
	{
	public:
		bulk_block( const driver_api& api, CUdeviceptr inputs )
		    : api_( api )
		    , memory_( api, kerneldec::semantics::bulk::block_bytes )
		{
			namespace bulk = kerneldec::semantics::bulk;
			std::array<CUtensorMap, bulk::tensor_maps.size()> maps{};
			static_assert( sizeof( CUtensorMap ) == bulk::map_bytes );
			for ( std::size_t index = 0; index < maps.size(); ++index )
			{
				const auto& layout = bulk::tensor_maps[ index ];
				const auto element = bulk::element_bytes( layout.type );
				std::array<cuuint64_t, 5> extents{};
				std::array<cuuint64_t, 4> strides{};
				std::array<cuuint32_t, 5> box{};
				std::array<cuuint32_t, 5> element_strides{};
				cuuint64_t stride = element;
				for ( unsigned dimension = 0; dimension < layout.rank; ++dimension )
				{
					extents[ dimension ] = layout.extents[ dimension ];
					box[ dimension ] = layout.box[ dimension ];
					element_strides[ dimension ] = 1;
					stride *= layout.extents[ dimension ];
					if ( dimension + 1 < layout.rank )
					{
						strides[ dimension ] = stride;
					}
				}
				const auto type = layout.type == bulk::element::u64
				    ? CU_TENSOR_MAP_DATA_TYPE_UINT64
				    : layout.type == bulk::element::s32
				    ? CU_TENSOR_MAP_DATA_TYPE_INT32
				    : layout.type == bulk::element::f32
				    ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32
				    : CU_TENSOR_MAP_DATA_TYPE_UINT32;
				const auto base = reinterpret_cast<void*>( layout.scratch
				        ? memory_.pointer() + bulk::scratch_offset
				        : inputs );
				if ( layout.im2col && layout.wide )
				{
					api.check(
					    api.tensor_map_encode_im2col_wide( &maps[ index ], type,
					        layout.rank, base, extents.data(), strides.data(),
					        layout.lower[ 0 ], layout.upper[ 0 ],
					        layout.channels, layout.pixels,
					        element_strides.data(),
					        CU_TENSOR_MAP_INTERLEAVE_NONE,
					        CU_TENSOR_MAP_IM2COL_WIDE_MODE_W,
					        CU_TENSOR_MAP_SWIZZLE_64B,
					        CU_TENSOR_MAP_L2_PROMOTION_NONE,
					        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE ),
					    "cuTensorMapEncodeIm2colWide" );
					continue;
				}
				if ( layout.im2col )
				{
					api.check( api.tensor_map_encode_im2col( &maps[ index ],
					               type, layout.rank, base, extents.data(),
					               strides.data(), layout.lower.data(),
					               layout.upper.data(), layout.channels,
					               layout.pixels, element_strides.data(),
					               CU_TENSOR_MAP_INTERLEAVE_NONE,
					               CU_TENSOR_MAP_SWIZZLE_NONE,
					               CU_TENSOR_MAP_L2_PROMOTION_NONE,
					               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE ),
					    "cuTensorMapEncodeIm2col" );
					continue;
				}
				api.check(
				    api.tensor_map_encode_tiled( &maps[ index ], type, layout.rank,
				        base, extents.data(), strides.data(), box.data(),
				        element_strides.data(), CU_TENSOR_MAP_INTERLEAVE_NONE,
				        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
				        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE ),
				    "cuTensorMapEncodeTiled" );
			}
			api.check(
			    api.copy_to_device( memory_.pointer(), maps.data(), sizeof( maps ) ),
			    "initialize tensor maps" );
		}

		CUdeviceptr pointer() const noexcept
		{
			return memory_.pointer();
		}

		void reset() const
		{
			namespace bulk = kerneldec::semantics::bulk;
			const std::vector<std::uint8_t> zeros(
			    bulk::block_bytes - bulk::scratch_offset );
			api_.check( api_.copy_to_device( memory_.pointer() + bulk::scratch_offset,
			                zeros.data(), zeros.size() ),
			    "zero bulk scratch rows and tensor-map slots" );
		}

	private:
		const driver_api& api_;
		allocation memory_;
	};

	class probe_object
	{
	public:
		probe_object( const driver_api& api, const kerneldec::semantics::resource& object )
		    : api_( api )
		    , object_( object )
		{
			namespace probes = kerneldec::semantics;
			CUDA_RESOURCE_DESC resource{};
			if ( object.kind == probes::resource_kind::buffer_texture )
			{
				const auto bytes = probes::resource_bytes( object, 0 );
				api_.check(
				    api_.memory_allocate( &buffer_, bytes.size() ), "cuMemAlloc" );
				api_.check(
				    api_.copy_to_device( buffer_, bytes.data(), bytes.size() ),
				    "upload texture buffer" );
				resource.resType = CU_RESOURCE_TYPE_LINEAR;
				resource.res.linear.devPtr = buffer_;
				resource.res.linear.format = format();
				resource.res.linear.numChannels = object.channels;
				resource.res.linear.sizeInBytes = bytes.size();
			}
			else
			{
				CUDA_ARRAY3D_DESCRIPTOR descriptor{};
				descriptor.Width = object.width;
				descriptor.Height = object.height;
				descriptor.Depth = object.depth;
				descriptor.Format = format();
				descriptor.NumChannels = object.channels;
				descriptor.Flags = ( object.layered ? CUDA_ARRAY3D_LAYERED : 0u )
				    | ( object.cubemap ? CUDA_ARRAY3D_CUBEMAP : 0u )
				    | ( object.kind == probes::resource_kind::surface
				            ? CUDA_ARRAY3D_SURFACE_LDST
				            : 0u );
				if ( object.levels > 1 )
				{
					api_.check( api_.mipmapped_array_create(
					                &mipmapped_, &descriptor, object.levels ),
					    "cuMipmappedArrayCreate" );
					resource.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
					resource.res.mipmap.hMipmappedArray = mipmapped_;
				}
				else
				{
					api_.check( api_.array_create( &array_, &descriptor ),
					    "cuArray3DCreate" );
					resource.resType = CU_RESOURCE_TYPE_ARRAY;
					resource.res.array.hArray = array_;
				}
				reset();
			}
			if ( object.kind == probes::resource_kind::surface )
			{
				api_.check( api_.surface_create( &handle_, &resource ),
				    "cuSurfObjectCreate" );
				return;
			}
			CUDA_TEXTURE_DESC texture{};
			for ( auto& mode : texture.addressMode )
			{
				mode = static_cast<CUaddress_mode>( object.address_mode );
			}
			texture.filterMode = object.linear_filter ? CU_TR_FILTER_MODE_LINEAR
			                                          : CU_TR_FILTER_MODE_POINT;
			texture.flags
			    = ( object.normalized_coordinates ? CU_TRSF_NORMALIZED_COORDINATES
			                                      : 0u )
			    | ( object.normalized_read || object.channel_kind == 'f'
			            ? 0u
			            : CU_TRSF_READ_AS_INTEGER );
			texture.mipmapFilterMode = CU_TR_FILTER_MODE_POINT;
			texture.maxMipmapLevelClamp = static_cast<float>( object.levels - 1 );
			api_.check( api_.texture_create( &handle_, &resource, &texture, nullptr ),
			    "cuTexObjectCreate" );
		}

		~probe_object()
		{
			if ( object_.kind == kerneldec::semantics::resource_kind::surface )
			{
				api_.surface_destroy( handle_ );
			}
			else if ( handle_ != 0 )
			{
				api_.texture_destroy( handle_ );
			}
			if ( mipmapped_ )
			{
				api_.mipmapped_array_destroy( mipmapped_ );
			}
			if ( array_ )
			{
				api_.array_destroy( array_ );
			}
			if ( buffer_ )
			{
				api_.memory_free( buffer_ );
			}
		}

		probe_object( const probe_object& ) = delete;
		probe_object& operator=( const probe_object& ) = delete;

		unsigned long long handle() const noexcept
		{
			return handle_;
		}

		void reset() const
		{
			for ( unsigned level = 0; level < object_.levels; ++level )
			{
				auto bytes = kerneldec::semantics::resource_bytes( object_, level );
				copy( level, bytes.data(), true );
			}
		}

		std::vector<std::uint8_t> read() const
		{
			auto bytes = kerneldec::semantics::resource_bytes( object_, 0 );
			copy( 0, bytes.data(), false );
			return bytes;
		}

	private:
		CUarray_format format() const
		{
			switch ( object_.channel_kind )
			{
			case 'f':
				return object_.channel_bits == 16 ? CU_AD_FORMAT_HALF
				                                  : CU_AD_FORMAT_FLOAT;
			case 's':
				return object_.channel_bits == 8 ? CU_AD_FORMAT_SIGNED_INT8
				    : object_.channel_bits == 16 ? CU_AD_FORMAT_SIGNED_INT16
				                                 : CU_AD_FORMAT_SIGNED_INT32;
			default:
				return object_.channel_bits == 8 ? CU_AD_FORMAT_UNSIGNED_INT8
				    : object_.channel_bits == 16 ? CU_AD_FORMAT_UNSIGNED_INT16
				                                 : CU_AD_FORMAT_UNSIGNED_INT32;
			}
		}

		void copy( unsigned level, std::uint8_t* host, bool upload ) const
		{
			const auto extent = kerneldec::semantics::level_extent( object_, level );
			CUarray target = array_;
			if ( mipmapped_ )
			{
				api_.check(
				    api_.mipmapped_array_level( &target, mipmapped_, level ),
				    "cuMipmappedArrayGetLevel" );
			}
			CUDA_MEMCPY3D copy{};
			const auto row = std::size_t{ extent[ 0 ] } * object_.channels
			    * ( object_.channel_bits / 8 );
			copy.WidthInBytes = row;
			copy.Height = std::max( 1u, extent[ 1 ] );
			copy.Depth = std::max( 1u, extent[ 2 ] );
			if ( upload )
			{
				copy.srcMemoryType = CU_MEMORYTYPE_HOST;
				copy.srcHost = host;
				copy.srcPitch = row;
				copy.srcHeight = copy.Height;
				copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
				copy.dstArray = target;
			}
			else
			{
				copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
				copy.srcArray = target;
				copy.dstMemoryType = CU_MEMORYTYPE_HOST;
				copy.dstHost = host;
				copy.dstPitch = row;
				copy.dstHeight = copy.Height;
			}
			api_.check( api_.copy_3d( &copy ), "cuMemcpy3D" );
		}

		const driver_api& api_;
		kerneldec::semantics::resource object_;
		CUdeviceptr buffer_{};
		CUarray array_{};
		CUmipmappedArray mipmapped_{};
		unsigned long long handle_{};
	};

	constexpr std::size_t guard_words = 16;
	constexpr unsigned block_size = 64;
	constexpr std::uint32_t sentinel = 0xa5c39e71u;

	struct dimensions
	{
		unsigned x = 1;
		unsigned y = 1;
		unsigned z = 1;
	};

	void launch( const driver_api& api, CUfunction function, dimensions grid, dimensions block,
	    std::span<void*> parameters )
	{
		api.check( api.launch_kernel( function, grid.x, grid.y, grid.z, block.x, block.y,
		               block.z, 0, nullptr, parameters.data(), nullptr ),
		    "cuLaunchKernel" );
		api.check( api.context_synchronize(), "cuCtxSynchronize" );
	}

	void launch_cluster( const driver_api& api, CUfunction function, dimensions grid,
	    dimensions block, dimensions cluster, std::span<void*> parameters )
	{
		CUlaunchAttribute attribute{};
		attribute.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
		attribute.value.clusterDim.x = cluster.x;
		attribute.value.clusterDim.y = cluster.y;
		attribute.value.clusterDim.z = cluster.z;
		CUlaunchConfig config{};
		config.gridDimX = grid.x;
		config.gridDimY = grid.y;
		config.gridDimZ = grid.z;
		config.blockDimX = block.x;
		config.blockDimY = block.y;
		config.blockDimZ = block.z;
		config.attrs = &attribute;
		config.numAttrs = 1;
		api.check( api.launch_kernel_ex( &config, function, parameters.data(), nullptr ),
		    "cuLaunchKernelEx" );
		api.check( api.context_synchronize(), "cuCtxSynchronize" );
	}

	std::vector<std::uint32_t> run_kernel( const driver_api& api, CUfunction function,
	    std::uint32_t n, unsigned blocks, const std::vector<std::uint32_t>& input_a,
	    const std::vector<std::uint32_t>& input_b, bool scratch_parameters )
	{
		const std::size_t bytes = input_a.size() * sizeof( std::uint32_t );
		allocation a( api, bytes );
		allocation b( api, bytes );
		allocation output( api, bytes );
		std::vector<std::uint32_t> result( input_a.size(), sentinel );
		api.check(
		    api.copy_to_device( a.pointer(), input_a.data(), bytes ), "copy input a" );
		api.check(
		    api.copy_to_device( b.pointer(), input_b.data(), bytes ), "copy input b" );
		api.check( api.copy_to_device( output.pointer(), result.data(), bytes ),
		    "initialize output guards" );

		CUdeviceptr a_parameter = a.pointer() + guard_words * sizeof( std::uint32_t );
		CUdeviceptr b_parameter = b.pointer() + guard_words * sizeof( std::uint32_t );
		CUdeviceptr output_parameter
		    = output.pointer() + guard_words * sizeof( std::uint32_t );
		CUdeviceptr scratch{};
		void* parameters[]
		    = { &a_parameter, &b_parameter, &output_parameter, &n, &scratch, &scratch };
		launch( api, function, { blocks }, { block_size },
		    std::span( parameters ).first( scratch_parameters ? 6 : 4 ) );
		api.check( api.copy_to_host( result.data(), output.pointer(), bytes ),
		    "read output and guards" );

		std::vector<std::uint32_t> input_after( input_a.size() );
		api.check(
		    api.copy_to_host( input_after.data(), a.pointer(), bytes ), "read input a" );
		EXPECT_EQ( input_after, input_a ) << "input a changed";
		api.check(
		    api.copy_to_host( input_after.data(), b.pointer(), bytes ), "read input b" );
		EXPECT_EQ( input_after, input_b ) << "input b changed";
		return result;
	}

	std::uint32_t matrix_checksum( std::uint32_t a, std::uint32_t b )
	{
		const auto element = []( std::uint32_t matrix, unsigned i, unsigned j )
		{ return ( matrix >> ( 8 * ( 2 * i + j ) ) ) & 255u; };
		std::uint32_t hash{};
		for ( unsigned i = 0; i < 2; ++i )
		{
			for ( unsigned j = 0; j < 2; ++j )
			{
				// All terms and their sum are exactly representable as float.
				const auto sum = element( a, i, j )
				    + element( a, i, 0 ) * element( b, 0, j )
				    + element( a, i, 1 ) * element( b, 1, j );
				hash = hash * 257u + sum;
			}
		}
		return hash;
	}

	enum class workload
	{
		add,
		mma,
		scan,
		transform,
		masked,
		loops
	};

	template <workload operation>
	void check_vectors( const driver_api& api, const module& original, const module& emitted )
	{
		constexpr std::array names{ "vector_add_u32", "cutlass_mma", "cub_block_scan",
		    "thrust_transform", "triton_masked", "loop_shapes" };
		const auto* name = names[ static_cast<std::size_t>( operation ) ];
		const auto original_entry = original.entry( name );
		const auto emitted_entry = emitted.entry( name );
		constexpr bool triton = operation == workload::masked;
		constexpr auto maximum = std::numeric_limits<std::uint32_t>::max();
		constexpr std::array<std::uint32_t, 8> values_a{
		    maximum, maximum, 0x80000000u, 0x7fffffffu, 0u, 17u, 0xfffffff0u, 0x12345678u };
		constexpr std::array<std::uint32_t, 8> values_b{
		    1u, maximum, 0x80000000u, 1u, 0u, 25u, 32u, 0xfedcba98u };
		for ( const std::uint32_t n : { 0u, 1u, 33u, 63u, 64u, 65u, 257u } )
		{
			if ( triton && !n )
			{
				continue;
			}
			SCOPED_TRACE( "n=" + std::to_string( n ) );
			const unsigned blocks
			    = ( n + block_size - 1 ) / block_size + ( triton ? 0u : 3u );
			const std::size_t words = 2 * guard_words + blocks * block_size;
			std::vector<std::uint32_t> a( words );
			std::vector<std::uint32_t> b( words );
			std::vector<std::uint32_t> expected( words, sentinel );
			for ( std::size_t index = 0; index < words; ++index )
			{
				a[ index ] = values_a[ index % values_a.size() ];
				b[ index ] = values_b[ index % values_b.size() ];
			}
			std::uint32_t prefix{};
			for ( std::uint32_t i = 0; i < n; ++i )
			{
				const auto index = guard_words + i;
				const auto x = a[ index ];
				const auto y = b[ index ];
				switch ( operation )
				{
				case workload::add:
					expected[ index ] = x + y;
					break;
				case workload::mma:
					expected[ index ] = matrix_checksum( x, y );
					break;
				case workload::scan:
					if ( i % block_size == 0 )
					{
						prefix = 0;
					}
					prefix += x ^ y;
					expected[ index ] = prefix;
					break;
				case workload::transform:
					expected[ index ]
					    = ( x ^ ( y >> 7 ) ) * 2654435761u + ( y ^ ( x << 5 ) );
					break;
				case workload::masked:
				{
					const auto mixed = ( x ^ ( y >> 7 ) ) * 33u + i;
					expected[ index ] = x < y ? mixed + y : mixed ^ ( x << 3 );
					break;
				}
				case workload::loops:
				{
					const auto field = []( std::uint32_t word, unsigned shift )
					{
						return static_cast<std::int32_t>(
						    ( word >> shift ) & 31u );
					};
					const auto stride_count = field( y, 0 );
					const auto signed_count = field( x, 0 ) + stride_count - 31;
					const auto countdown = field( x, 6 );
					const auto bits
					    = std::min( field( x, 11 ), std::countr_one( y ) );
					const auto rows = field( x, 16 );
					const auto columns = field( y, 5 );

					std::uint32_t hash = i + ( x ^ y );
					for ( std::int32_t step = 0; step < signed_count; ++step )
					{
						hash = ( hash * 33u )
						    ^ static_cast<std::uint32_t>( step );
					}
					for ( std::int32_t step = 0; step < stride_count; ++step )
					{
						hash = ( hash * 17u )
						    ^ static_cast<std::uint32_t>( 3 * step + 2 );
					}
					for ( std::int32_t step = 0; step < countdown; ++step )
					{
						hash = ( hash * 5u )
						    ^ static_cast<std::uint32_t>(
						        countdown - step );
					}
					for ( std::int32_t step = 0; step < bits; ++step )
					{
						hash = hash * 13u
						    + static_cast<std::uint32_t>( step );
					}
					hash ^= static_cast<std::uint32_t>( bits );
					for ( std::int32_t row = 0; row < rows; ++row )
					{
						hash
						    = hash * 7u + static_cast<std::uint32_t>( row );
						for ( std::int32_t col = 0; col < columns; ++col )
						{
							hash = ( hash * 11u )
							    ^ static_cast<std::uint32_t>( col );
						}
					}
					expected[ index ] = hash;
					break;
				}
				}
			}

			std::vector<std::uint32_t> original_output;
			{
				SCOPED_TRACE( "original PTX" );
				original_output
				    = run_kernel( api, original_entry, n, blocks, a, b, triton );
				EXPECT_EQ( original_output, expected )
				    << "CPU reference or output guards differ";
			}
			{
				SCOPED_TRACE( "freshly emitted/recompiled PTX" );
				const auto emitted_output
				    = run_kernel( api, emitted_entry, n, blocks, a, b, triton );
				EXPECT_EQ( emitted_output, expected )
				    << "CPU reference or output guards differ";
				EXPECT_EQ( emitted_output, original_output )
				    << "PTX differential mismatch";
			}
			std::cout << "[ CUDA     ] Executed original and emitted PTX: n=" << n
			          << ", grid=(" << blocks << ",1,1), block=(" << block_size
			          << ",1,1)\n";
		}
	}

	std::uint32_t mix_reference( std::uint32_t value, std::uint32_t salt )
	{
		return ( value ^ salt ) * 2654435761u + ( value >> 7 );
	}

	std::vector<std::uint32_t> run_block_reduce( const driver_api& api, CUfunction function,
	    unsigned blocks, unsigned threads, std::uint32_t salt,
	    const std::vector<std::uint32_t>& input )
	{
		const std::size_t input_bytes = input.size() * sizeof( std::uint32_t );
		std::vector<std::uint32_t> result( blocks + 2 * guard_words, sentinel );
		const std::size_t output_bytes = result.size() * sizeof( std::uint32_t );
		allocation in( api, input_bytes );
		allocation out( api, output_bytes );
		api.check(
		    api.copy_to_device( in.pointer(), input.data(), input_bytes ), "copy input" );
		api.check( api.copy_to_device( out.pointer(), result.data(), output_bytes ),
		    "initialize output guards" );
		CUdeviceptr input_parameter = in.pointer() + guard_words * sizeof( std::uint32_t );
		CUdeviceptr output_parameter
		    = out.pointer() + guard_words * sizeof( std::uint32_t );
		void* parameters[] = { &input_parameter, &output_parameter, &salt };
		launch( api, function, { blocks }, { threads }, parameters );
		api.check( api.copy_to_host( result.data(), out.pointer(), output_bytes ),
		    "read output and guards" );
		std::vector<std::uint32_t> input_after( input.size() );
		api.check( api.copy_to_host( input_after.data(), in.pointer(), input_bytes ),
		    "read input" );
		EXPECT_EQ( input_after, input ) << "input changed";
		return result;
	}

	// Use multiple warps so the shared-memory reduction depends on CTA barriers.
	void check_block_reduce_mix(
	    const driver_api& api, const module& original, const module& emitted )
	{
		const auto original_entry = original.entry( "block_reduce_mix" );
		const auto emitted_entry = emitted.entry( "block_reduce_mix" );
		constexpr unsigned blocks = 3;
		for ( const unsigned threads : { 1u, 32u, 64u, 256u } )
		{
			for ( const std::uint32_t salt : { 0u, 0x9e3779b9u, 0xffffffffu } )
			{
				SCOPED_TRACE( "threads=" + std::to_string( threads )
				    + ", salt=" + std::to_string( salt ) );
				std::vector<std::uint32_t> input(
				    blocks * threads + 2 * guard_words );
				for ( std::size_t index = 0; index < input.size(); ++index )
				{
					input[ index ]
					    = static_cast<std::uint32_t>( index * 0x01000193u )
					    ^ 0x811c9dc5u;
				}
				std::vector<std::uint32_t> expected(
				    blocks + 2 * guard_words, sentinel );
				for ( unsigned block = 0; block < blocks; ++block )
				{
					std::uint32_t sum = 0;
					for ( unsigned lane = 0; lane < threads; ++lane )
					{
						sum += mix_reference(
						    input[ guard_words + block * threads + lane ],
						    salt );
					}
					expected[ guard_words + block ] = sum;
				}
				const auto original_output = run_block_reduce(
				    api, original_entry, blocks, threads, salt, input );
				EXPECT_EQ( original_output, expected )
				    << "original PTX vs CPU (including guards)";
				const auto emitted_output = run_block_reduce(
				    api, emitted_entry, blocks, threads, salt, input );
				EXPECT_EQ( emitted_output, expected )
				    << "recompiled PTX vs CPU (including guards)";
				EXPECT_EQ( emitted_output, original_output )
				    << "recompiled PTX vs original PTX";
			}
		}
		std::cout << "[ CUDA     ] Executed original and emitted block_reduce_mix: 4 block "
		             "sizes x 3 salts, grid=("
		          << blocks << ",1,1)\n";
	}

	std::uint32_t lineinfo_calls_reference( std::uint32_t value, std::uint32_t salt )
	{
		std::uint32_t result = 0;
		switch ( value % 3 )
		{
		case 0:
			result = ( ( value << 5 ) | ( value >> 27 ) ) ^ salt;
			break;
		case 1:
			result = value * 2654435761u + salt;
			break;
		default:
			result = salt - ( value >> 3 );
			break;
		}
		switch ( result & 7 )
		{
		case 0:
			return result + 11;
		case 1:
			return result ^ 0x5a5au;
		case 2:
			return result * 3;
		case 3:
			return result - 77;
		case 4:
			return ~result;
		case 5:
			return result >> 2;
		case 6:
			return result << 1;
		default:
			return result;
		}
	}

	// Match the by-value PTX parameter layout: 32 bytes aligned to 8, then 64 bytes.
	struct struct_params_particle
	{
		float position[ 3 ];
		std::int32_t id;
		double mass;
		std::uint8_t flags[ 3 ];
		std::int16_t level;
	};
	static_assert( sizeof( struct_params_particle ) == 32 );

	struct struct_params_table
	{
		std::uint32_t values[ 16 ];
	};

	std::vector<std::uint32_t> run_words( const driver_api& api, CUfunction function,
	    std::size_t words, unsigned blocks, std::span<void*> head, std::span<void*> tail,
	    std::span<const std::uint32_t> input = {} )
	{
		std::vector<std::uint32_t> result( words + 2 * guard_words, sentinel );
		const auto bytes = result.size() * sizeof( std::uint32_t );
		const allocation output( api, bytes );
		api.check( api.copy_to_device( output.pointer(), result.data(), bytes ),
		    "initialize output and guards" );
		const allocation source( api, std::max<std::size_t>( input.size_bytes(), 4 ) );
		if ( !input.empty() )
		{
			api.check( api.copy_to_device(
			               source.pointer(), input.data(), input.size_bytes() ),
			    "copy input" );
		}
		CUdeviceptr input_parameter = source.pointer();
		CUdeviceptr output_parameter
		    = output.pointer() + guard_words * sizeof( std::uint32_t );
		std::vector<void*> parameters( head.begin(), head.end() );
		if ( !input.empty() )
		{
			parameters.insert( parameters.begin(), &input_parameter );
		}
		parameters.push_back( &output_parameter );
		parameters.insert( parameters.end(), tail.begin(), tail.end() );
		launch( api, function, { blocks }, { block_size }, parameters );
		api.check( api.copy_to_host( result.data(), output.pointer(), bytes ),
		    "read output and guards" );
		return result;
	}

	// tests/fixtures/linked_module.ptx with linked_module_library.ptx: word k of thread t.
	std::uint32_t linked_module_reference(
	    std::uint32_t thread, std::uint32_t seed, unsigned word )
	{
		constexpr std::array<std::uint32_t, 8> table{
		    0x11, 0x2222, 0x333333, 0x44444444, 0x55, 0x66, 0x77, 0x88 };
		constexpr std::array<std::uint8_t, 64> tail{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9,
		    7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3, 2, 7, 9, 5, 0, 2, 8, 8, 4, 1, 9, 7,
		    1, 6, 9, 3, 9, 9, 3, 7, 5, 1, 0, 5, 8, 2, 0, 9, 7, 4, 9, 4, 4, 5, 9, 2 };
		constexpr std::uint32_t scale = 0x5ca1e;
		const auto mix = []( std::uint32_t value, std::uint64_t salt )
		{
			return ( ( value * 3u ) ^ static_cast<std::uint32_t>( salt >> 32 ) )
			    + static_cast<std::uint32_t>( salt );
		};
		const auto salt = std::uint64_t{ seed } << 32;
		const auto value = table[ thread & 7 ];
		const auto key = mix( thread ^ seed, salt | thread );
		const auto cached = mix( value, salt | thread );
		const bool local_first = ( ( thread ^ seed ) & 1u ) == 0;
		switch ( word )
		{
		case 0:
			return value;
		case 1:
		case 6:
			return scale;
		case 2:
			return key;
		case 3:
			return table[ 2 ];
		case 4:
			return 4;
		case 5:
			return mix( thread, salt );
		case 7:
			return 6 + 10;
		case 8:
			return 8;
		case 9:
			return tail[ thread ];
		case 10:
			return thread + key;
		case 11:
			return value ^ key;
		case 12:
			return seed - key;
		case 13:
			return value - seed;
		case 14:
			return 19;
		case 15:
			return cached;
		case 16:
		case 20:
			return 1; // Both address forms match the library's pointer.
		case 17:
			return value + cached;
		case 18:
			return seed ^ cached;
		case 19:
			return thread - cached;
		case 21:
			return cached - thread;
		case 22:
			return 1; // Distinct table entries match the local and linked addresses.
		case 23:
			return ( local_first ? cached : key ) + value;
		case 24:
			return ( local_first ? key : seed ) ^ value;
		case 25:
			return ( local_first ? seed : cached ) - value;
		case 26:
			return ( local_first ? key : cached ) + value;
		case 27:
			return ( local_first ? seed : key ) ^ value;
		default:
			return ( local_first ? cached : seed ) - value;
		}
	}

	void check_linked_module(
	    const driver_api& api, const module& original, const module& emitted )
	{
		constexpr unsigned threads = 64;
		constexpr unsigned words = 29;
		for ( const std::uint32_t seed : { 0u, 0x1234567u, 0xffffffffu } )
		{
			SCOPED_TRACE( "seed=" + std::to_string( seed ) );
			for ( const auto* tested : { &original, &emitted } )
			{
				const std::size_t count = 2 * guard_words + threads * words;
				const std::size_t bytes = count * sizeof( std::uint32_t );
				allocation out( api, bytes );
				std::vector<std::uint32_t> result( count, sentinel );
				api.check(
				    api.copy_to_device( out.pointer(), result.data(), bytes ),
				    "initialize output guards" );
				CUdeviceptr output
				    = out.pointer() + guard_words * sizeof( std::uint32_t );
				std::uint32_t seed_parameter = seed;
				void* parameters[]{ &output, &seed_parameter };
				launch( api, tested->entry( "linked_module" ), { 1 }, { threads },
				    parameters );
				api.check( api.copy_to_host( result.data(), out.pointer(), bytes ),
				    "read output and guards" );
				for ( std::size_t index = 0; index < count; ++index )
				{
					const auto local = index - guard_words;
					const bool guard
					    = index < guard_words || local >= threads * words;
					EXPECT_EQ( result[ index ],
					    guard ? sentinel
					          : linked_module_reference(
					                static_cast<std::uint32_t>( local / words ),
					                seed,
					                static_cast<unsigned>( local % words ) ) )
					    << ( tested == &original ? "original" : "emitted" )
					    << " word " << index;
				}
			}
		}
	}

	void check_struct_params(
	    const driver_api& api, const module& original, const module& emitted )
	{
		struct_params_particle body{
		    { 1.5f, -2.25f, 3.0e10f }, -77, 12345.678, { 200, 7, 255 }, -300 };
		struct_params_table weights{};
		struct_params_table lookup{};
		for ( std::uint32_t index = 0; index < 16; ++index )
		{
			weights.values[ index ] = index * 0x9e3779b1u;
			lookup.values[ index ] = ~index << ( index % 7 );
		}
		float scale = 0.375f;
		double offset = -3.5;
		double bias = 1.0 / 3.0;
		for ( std::uint32_t count : { 0u, 1u, 77u, 300u } )
		{
			SCOPED_TRACE( "count=" + std::to_string( count ) );
			const unsigned blocks = ( count + block_size - 1 ) / block_size + 1;
			std::vector<std::uint32_t> expected(
			    4 * count + 2 * guard_words, sentinel );
			for ( std::uint32_t index = 0; index < count; ++index )
			{
				auto* word = &expected[ guard_words + index * 4 ];
				word[ 0 ] = weights.values[ index % 16 ]
				    ^ lookup.values[ index * 7 % 16 ];
				word[ 1 ] = std::bit_cast<std::uint32_t>(
				    body.position[ index % 3 ] * scale );
				word[ 2 ] = static_cast<std::uint32_t>(
				                static_cast<std::int64_t>( body.mass * offset ) )
				    + static_cast<std::uint32_t>( body.id );
				word[ 3 ] = body.flags[ index % 3 ]
				    + static_cast<std::uint32_t>( body.level );
			}
			std::array<void*, 5> head{ &body, &weights, &lookup, &scale, &offset };
			std::array<void*, 1> tail{ &count };
			const auto original_output = run_words(
			    api, original.entry( "struct_params" ), 4 * count, blocks, head, tail );
			EXPECT_EQ( original_output, expected ) << "original PTX vs CPU";
			const auto emitted_output = run_words(
			    api, emitted.entry( "struct_params" ), 4 * count, blocks, head, tail );
			EXPECT_EQ( emitted_output, expected ) << "recompiled PTX vs CPU";

			std::vector<std::uint32_t> input( std::max<std::uint32_t>( count, 1 ) );
			std::vector<std::uint32_t> scaled( count + 2 * guard_words, sentinel );
			for ( std::uint32_t index = 0; index < count; ++index )
			{
				const float value
				    = static_cast<float>( static_cast<int>( index ) - 150 )
				    * 1.25e-3f;
				input[ index ] = std::bit_cast<std::uint32_t>( value );
				scaled[ guard_words + index ] = std::bit_cast<std::uint32_t>(
				    static_cast<float>( static_cast<double>( value ) * bias )
				    * scale );
			}
			std::array<void*, 2> scaled_head{ &scale, &bias };
			constexpr const char* mangled = "_Z13scaled_valuesPKffdPjj";
			EXPECT_EQ( run_words( api, original.entry( mangled ), count, blocks,
			               scaled_head, tail, input ),
			    scaled )
			    << "original PTX vs CPU";
			EXPECT_EQ( run_words( api, emitted.entry( mangled ), count, blocks,
			               scaled_head, tail, input ),
			    scaled )
			    << "recompiled PTX vs CPU";
		}
		std::cout
		    << "[ CUDA     ] Executed original and emitted struct_params: 2 kernels x 4 "
		       "counts\n";
	}

	// The fixture's launch bounds cap blocks at 128 threads.
	void check_lineinfo_calls(
	    const driver_api& api, const module& original, const module& emitted )
	{
		constexpr const char* symbol = "_Z14lineinfo_callsPKjPjjj";
		const auto original_entry = original.entry( symbol );
		const auto emitted_entry = emitted.entry( symbol );
		for ( const unsigned threads : { 32u, 128u } )
		{
			for ( const std::uint32_t salt : { 0u, 0x9e3779b9u, 0xffffffffu } )
			{
				for ( const std::uint32_t count : { 0u, 1u, 77u, 300u } )
				{
					SCOPED_TRACE( "threads=" + std::to_string( threads )
					    + ", salt=" + std::to_string( salt )
					    + ", count=" + std::to_string( count ) );
					const unsigned blocks
					    = ( count + threads - 1 ) / threads + 1;
					const std::size_t words
					    = 2 * guard_words + blocks * threads;
					std::vector<std::uint32_t> input( words );
					for ( std::size_t index = 0; index < words; ++index )
					{
						input[ index ] = static_cast<std::uint32_t>(
						                     index * 0x9e3779b1u )
						    ^ static_cast<std::uint32_t>( index >> 3 );
					}
					std::vector<std::uint32_t> expected( words, sentinel );
					for ( std::size_t index = 0; index < count; ++index )
					{
						expected[ guard_words + index ]
						    = lineinfo_calls_reference(
						        input[ guard_words + index ], salt );
					}
					const auto run = [ & ]( CUfunction function )
					{
						const std::size_t bytes
						    = words * sizeof( std::uint32_t );
						allocation in( api, bytes );
						allocation out( api, bytes );
						std::vector<std::uint32_t> result(
						    words, sentinel );
						api.check( api.copy_to_device(
						               in.pointer(), input.data(), bytes ),
						    "copy input" );
						api.check( api.copy_to_device( out.pointer(),
						               result.data(), bytes ),
						    "initialize output guards" );
						CUdeviceptr input_parameter = in.pointer()
						    + guard_words * sizeof( std::uint32_t );
						CUdeviceptr output_parameter = out.pointer()
						    + guard_words * sizeof( std::uint32_t );
						std::uint32_t count_parameter = count;
						std::uint32_t salt_parameter = salt;
						void* parameters[]
						    = { &input_parameter, &output_parameter,
						        &count_parameter, &salt_parameter };
						launch( api, function, { blocks }, { threads },
						    parameters );
						api.check( api.copy_to_host( result.data(),
						               out.pointer(), bytes ),
						    "read output and guards" );
						std::vector<std::uint32_t> input_after( words );
						api.check( api.copy_to_host( input_after.data(),
						               in.pointer(), bytes ),
						    "read input" );
						EXPECT_EQ( input_after, input ) << "input changed";
						return result;
					};
					const auto original_output = run( original_entry );
					EXPECT_EQ( original_output, expected )
					    << "original PTX vs CPU";
					const auto emitted_output = run( emitted_entry );
					EXPECT_EQ( emitted_output, expected )
					    << "recompiled PTX vs CPU";
					EXPECT_EQ( emitted_output, original_output )
					    << "recompiled PTX vs original PTX";
				}
			}
		}
		std::cout
		    << "[ CUDA     ] Executed original and emitted lineinfo_calls: 2 block sizes "
		       "x 3 salts x 4 counts\n";
	}

	// struct_calls.cu: 12-, 16-, and 24-byte structs passed to and returned from
	// __noinline__ device functions, one through a function pointer.
	std::array<std::uint32_t, 10> struct_calls_reference(
	    std::uint32_t word, std::uint32_t index )
	{
		const std::array<std::uint32_t, 3> value{ word, word * 7u, word + 5u };
		const auto turned = ( word & 1u ) != 0
		    ? std::array{ value[ 1 ] ^ index, value[ 2 ] + index, value[ 0 ] * 3u }
		    : std::array{ value[ 2 ] - index, value[ 0 ] ^ ( value[ 1 ] >> 3 ),
		          value[ 1 ] * index + 1u };
		const std::array left{ 1.5f * static_cast<float>( turned[ 0 ] & 0xffffu ),
		    static_cast<float>( word >> 24 ),
		    -0.25f * static_cast<float>( turned[ 2 ] & 0xffu ),
		    static_cast<float>( turned[ 1 ] & 0xffu ) };
		const std::array right{ 0.5f, static_cast<float>( turned[ 2 ] & 0xffffu ), 3.0f,
		    static_cast<float>( index ) };
		const std::array mixed{ left[ 0 ] + right[ 3 ], left[ 1 ] * right[ 2 ],
		    left[ 2 ] - right[ 1 ], left[ 3 ] + right[ 0 ] };
		const std::uint64_t low
		    = 0x100000000ull * index + word + static_cast<std::uint64_t>( turned[ 0 ] );
		const double high = static_cast<double>( word & 0xfffu ) / 8.0
		    * static_cast<double>( turned[ 2 ] );
		const auto bits
		    = []( float value ) { return std::bit_cast<std::uint32_t>( value ); };
		return { turned[ 0 ], turned[ 1 ], turned[ 2 ], bits( mixed[ 0 ] ),
		    bits( mixed[ 1 ] ), bits( mixed[ 2 ] ), bits( mixed[ 3 ] ),
		    static_cast<std::uint32_t>( low >> 32 ) ^ static_cast<std::uint32_t>( low ),
		    turned[ 2 ] ^ turned[ 1 ],
		    static_cast<std::uint32_t>( std::bit_cast<std::uint64_t>( high ) >> 20 ) };
	}

	void check_struct_calls(
	    const driver_api& api, const module& original, const module& emitted )
	{
		constexpr const char* symbol = "_Z12struct_callsPKjPjj";
		constexpr std::size_t row = 10;
		const auto original_entry = original.entry( symbol );
		const auto emitted_entry = emitted.entry( symbol );
		for ( const unsigned threads : { 32u, 256u } )
		{
			for ( const std::uint32_t count : { 0u, 1u, 77u, 600u } )
			{
				SCOPED_TRACE( "threads=" + std::to_string( threads )
				    + ", count=" + std::to_string( count ) );
				const unsigned blocks = ( count + threads - 1 ) / threads + 1;
				const std::size_t lanes = std::size_t{ blocks } * threads;
				std::vector<std::uint32_t> input( 2 * guard_words + lanes );
				for ( std::size_t index = 0; index < input.size(); ++index )
				{
					input[ index ]
					    = static_cast<std::uint32_t>( index * 0x9e3779b1u )
					    ^ static_cast<std::uint32_t>( index << 7 );
				}
				const std::size_t words = 2 * guard_words + row * lanes;
				std::vector<std::uint32_t> expected( words, sentinel );
				for ( std::uint32_t index = 0; index < count; ++index )
				{
					const auto values = struct_calls_reference(
					    input[ guard_words + index ], index );
					std::ranges::copy(
					    values, expected.begin() + guard_words + row * index );
				}
				const auto run = [ & ]( CUfunction function )
				{
					const std::size_t input_bytes
					    = input.size() * sizeof( std::uint32_t );
					const std::size_t bytes = words * sizeof( std::uint32_t );
					allocation in( api, input_bytes );
					allocation out( api, bytes );
					std::vector<std::uint32_t> result( words, sentinel );
					api.check( api.copy_to_device(
					               in.pointer(), input.data(), input_bytes ),
					    "copy input" );
					api.check( api.copy_to_device(
					               out.pointer(), result.data(), bytes ),
					    "initialize output guards" );
					CUdeviceptr input_parameter
					    = in.pointer() + guard_words * sizeof( std::uint32_t );
					CUdeviceptr output_parameter
					    = out.pointer() + guard_words * sizeof( std::uint32_t );
					std::uint32_t count_parameter = count;
					void* parameters[] = {
					    &input_parameter, &output_parameter, &count_parameter };
					launch(
					    api, function, { blocks }, { threads }, parameters );
					api.check(
					    api.copy_to_host( result.data(), out.pointer(), bytes ),
					    "read output and guards" );
					std::vector<std::uint32_t> input_after( input.size() );
					api.check( api.copy_to_host( input_after.data(),
					               in.pointer(), input_bytes ),
					    "read input" );
					EXPECT_EQ( input_after, input ) << "input changed";
					return result;
				};
				const auto original_output = run( original_entry );
				EXPECT_EQ( original_output, expected ) << "original PTX vs CPU";
				const auto emitted_output = run( emitted_entry );
				EXPECT_EQ( emitted_output, expected ) << "recompiled PTX vs CPU";
				EXPECT_EQ( emitted_output, original_output )
				    << "recompiled PTX vs original PTX";
			}
		}
		std::cout
		    << "[ CUDA     ] Executed original and emitted struct_calls: 2 block sizes "
		       "x 4 counts\n";
	}

	template <std::size_t ParameterCount>
	std::vector<std::uint32_t> run_probe( const driver_api& api, CUfunction function,
	    dimensions grid, dimensions block, std::size_t words,
	    const std::array<void*, ParameterCount>& arguments )
	{
		std::vector<std::uint32_t> result( words + 2 * guard_words, sentinel );
		const auto bytes = result.size() * sizeof( std::uint32_t );
		const allocation output( api, bytes );
		api.check( api.copy_to_device( output.pointer(), result.data(), bytes ),
		    "initialize probe output and guards" );
		CUdeviceptr output_parameter
		    = output.pointer() + guard_words * sizeof( std::uint32_t );
		std::array<void*, ParameterCount + 1> parameters{ &output_parameter };
		for ( std::size_t index = 0; index < ParameterCount; ++index )
		{
			parameters[ index + 1 ] = arguments[ index ];
		}
		launch( api, function, grid, block, parameters );
		api.check( api.copy_to_host( result.data(), output.pointer(), bytes ),
		    "read probe output and guards" );
		return result;
	}

	template <std::size_t ParameterCount>
	void compare_probe( const driver_api& api, const module& original, const module& emitted,
	    const char* entry, dimensions grid, dimensions block,
	    const std::vector<std::uint32_t>& reference,
	    const std::array<void*, ParameterCount>& arguments )
	{
		SCOPED_TRACE( entry );
		std::vector<std::uint32_t> expected( guard_words, sentinel );
		expected.insert( expected.end(), reference.begin(), reference.end() );
		expected.insert( expected.end(), guard_words, sentinel );
		const auto original_output = run_probe(
		    api, original.entry( entry ), grid, block, reference.size(), arguments );
		EXPECT_EQ( original_output, expected ) << "original PTX vs CPU (including guards)";
		const auto emitted_output = run_probe(
		    api, emitted.entry( entry ), grid, block, reference.size(), arguments );
		EXPECT_EQ( emitted_output, expected ) << "recompiled PTX vs CPU (including guards)";
		EXPECT_EQ( emitted_output, original_output ) << "recompiled PTX vs original PTX";
	}

	std::vector<std::uint32_t> arithmetic_reference(
	    std::uint32_t loaded, std::uint32_t word32, std::uint64_t word64 )
	{
		const auto low = static_cast<std::uint32_t>( word64 );
		constexpr auto negative_one32 = std::numeric_limits<std::uint32_t>::max();
		constexpr auto negative_one64 = std::numeric_limits<std::uint64_t>::max();
		const std::array<std::uint64_t, 29> results{
		    word32,
		    low,
		    loaded,
		    word32,
		    low,
		    static_cast<std::uint32_t>( 0x180000001ull ),
		    std::uint64_t{ loaded } * loaded,
		    std::uint64_t{ loaded } * 0xffffffffu,
		    0xffffffffull * loaded,
		    static_cast<std::uint32_t>( loaded + 1u ),
		    static_cast<std::uint32_t>( word32 + 1u ),
		    word64 + 1u,
		    word64 + 1u,
		    static_cast<std::uint32_t>( 1u + loaded ),
		    negative_one64 + word64,
		    static_cast<std::uint32_t>( loaded + negative_one32 ),
		    word64 + negative_one64,
		    word64 << 0u,
		    word64 << 1u,
		    word64 << 31u,
		    word64 << 32u,
		    word64 << 63u,
		    std::uint64_t{ 0x8000000100000001ull } << 1u,
		    low,
		    static_cast<std::uint32_t>( word32 + negative_one32 ),
		    std::uint64_t{ 0x7fffffffffffffffull } + 1u,
		    std::uint32_t{ 0x7fffffffu } + 1u,
		    static_cast<std::uint32_t>( word32 + loaded ),
		    word64 + std::uint64_t{ loaded },
		};
		std::vector<std::uint32_t> reference;
		reference.reserve( results.size() * 66 );
		for ( const auto value : results )
		{
			reference.push_back( static_cast<std::uint32_t>( value ) );
			reference.push_back( static_cast<std::uint32_t>( 0x180000001ull ) );
			for ( unsigned bit = 64; bit != 0; --bit )
			{
				reference.push_back(
				    static_cast<std::uint32_t>( ( value >> ( bit - 1 ) ) & 1u ) );
			}
		}
		return reference;
	}

	template <typename Value> std::array<bool, 6> relations( Value a, Value b )
	{
		return { a == b, a != b, a<b, a <= b, a> b, a >= b };
	}

	struct comparison_values
	{
		std::uint32_t a32;
		std::uint32_t b32;
		std::uint64_t a64;
		std::uint64_t b64;
	};

	std::vector<std::uint32_t> comparison_reference( comparison_values values )
	{
		std::vector<std::uint32_t> reference;
		reference.reserve( 72 );
		const auto append_type = [ & ]<typename Value>( Value a, Value b, Value boundary )
		{
			const auto registers = relations( a, b );
			const auto right_immediate = relations( a, boundary );
			const auto left_immediate = relations( boundary, b );
			for ( std::size_t relation = 0; relation < registers.size(); ++relation )
			{
				reference.push_back( registers[ relation ] );
				reference.push_back( right_immediate[ relation ] );
				reference.push_back( left_immediate[ relation ] );
			}
		};
		append_type( values.a32, values.b32, std::uint32_t{ 0x80000000u } );
		append_type( std::bit_cast<std::int32_t>( values.a32 ),
		    std::bit_cast<std::int32_t>( values.b32 ),
		    std::numeric_limits<std::int32_t>::min() );
		append_type( values.a64, values.b64, std::uint64_t{ 0x8000000000000000ull } );
		append_type( std::bit_cast<std::int64_t>( values.a64 ),
		    std::bit_cast<std::int64_t>( values.b64 ),
		    std::numeric_limits<std::int64_t>::min() );
		return reference;
	}

	std::vector<std::uint32_t> builtin_reference( dimensions grid, dimensions block )
	{
		std::vector<std::uint32_t> reference;
		reference.reserve( grid.x * grid.y * grid.z * block.x * block.y * block.z * 9 );
		for ( unsigned bz = 0; bz < grid.z; ++bz )
		{
			for ( unsigned by = 0; by < grid.y; ++by )
			{
				for ( unsigned bx = 0; bx < grid.x; ++bx )
				{
					for ( unsigned tz = 0; tz < block.z; ++tz )
					{
						for ( unsigned ty = 0; ty < block.y; ++ty )
						{
							for ( unsigned tx = 0; tx < block.x; ++tx )
							{
								reference.insert( reference.end(),
								    { tx, ty, tz, block.x, block.y,
								        block.z, bx, by, bz } );
							}
						}
					}
				}
			}
		}
		return reference;
	}

	void check_semantics( const driver_api& api, const module& original, const module& emitted )
	{
		struct arithmetic_values
		{
			std::uint32_t loaded;
			std::uint32_t word32;
			std::uint64_t word64;
		};
		constexpr std::array arithmetic_cases{
		    arithmetic_values{ 0xffffffffu, 0x80000000u, 0xffffffffffffffffull },
		    arithmetic_values{ 0x80000001u, 0xffffffffu, 0x7fffffff80000001ull },
		    arithmetic_values{ 0u, 0u, 0u },
		    arithmetic_values{ 0x7fffffffu, 0x7fffffffu, 0x8000000000000001ull },
		};
		for ( auto values : arithmetic_cases )
		{
			SCOPED_TRACE( "arithmetic word64=" + std::to_string( values.word64 ) );
			const std::array<std::uint32_t, 3> input{
			    sentinel, values.loaded, sentinel };
			const allocation device_input( api, sizeof( input ) );
			api.check( api.copy_to_device(
			               device_input.pointer(), input.data(), sizeof( input ) ),
			    "initialize arithmetic input and guards" );
			auto input_parameter = device_input.pointer() + sizeof( std::uint32_t );
			const std::array<void*, 3> parameters{
			    &input_parameter, &values.word32, &values.word64 };
			compare_probe( api, original, emitted, "arithmetic_probe", {}, { 29 },
			    arithmetic_reference( values.loaded, values.word32, values.word64 ),
			    parameters );
			std::array<std::uint32_t, 3> input_after{};
			api.check( api.copy_to_host( input_after.data(), device_input.pointer(),
			               sizeof( input_after ) ),
			    "read arithmetic input and guards" );
			EXPECT_EQ( input_after, input ) << "arithmetic input changed";
		}

		constexpr std::array comparison_cases{
		    comparison_values{
		        0x80000000u, 0x7fffffffu, 0x8000000000000000ull, 0x7fffffffffffffffull },
		    comparison_values{
		        0x7fffffffu, 0x80000000u, 0x7fffffffffffffffull, 0x8000000000000000ull },
		    comparison_values{
		        0x80000000u, 0x80000000u, 0x8000000000000000ull, 0x8000000000000000ull },
		    comparison_values{ 0u, 0xffffffffu, 0u, 0xffffffffffffffffull },
		    comparison_values{ 0xffffffffu, 0u, 0xffffffffffffffffull, 0u },
		    comparison_values{
		        0xffffffffu, 0xffffffffu, 0xffffffffffffffffull, 0xffffffffffffffffull },
		    comparison_values{ 0u, 0u, 0u, 0u },
		    comparison_values{ 1u, 2u, 1u, 2u },
		};
		for ( auto values : comparison_cases )
		{
			SCOPED_TRACE( "comparison a64=" + std::to_string( values.a64 )
			    + " b64=" + std::to_string( values.b64 ) );
			const std::array<void*, 4> parameters{
			    &values.a32, &values.b32, &values.a64, &values.b64 };
			compare_probe( api, original, emitted, "comparison_probe", {}, { 24 },
			    comparison_reference( values ), parameters );
		}

		constexpr dimensions grid{ 2, 3, 4 };
		constexpr dimensions block{ 5, 6, 7 };
		compare_probe( api, original, emitted, "builtin_probe", grid, block,
		    builtin_reference( grid, block ), std::array<void*, 0>{} );
	}

	// One thread per CTA. Oversubscribe even with single-CTA clusters, and use
	// nontrivial y and z so swapped or dropped coordinate components are visible.
	constexpr dimensions cancellation_grid{ 66, 17, 17 };
	struct cancellation_record
	{
		std::uint32_t status;
		std::array<std::uint32_t, 3> coordinates;
		std::array<std::uint32_t, 3> scalar;
		std::array<std::uint32_t, 3> guarded;
		bool operator==( const cancellation_record& ) const = default;
	};
	static_assert( sizeof( cancellation_record ) == 40 );
	constexpr cancellation_record untouched_record{ sentinel, { sentinel, sentinel, sentinel },
	    { sentinel, sentinel, sentinel }, { sentinel, sentinel, sentinel } };

	void check_cancellations( std::span<const cancellation_record> records,
	    kerneldec::semantics::cancellation_probe kind, unsigned width, bool active )
	{
		using enum kerneldec::semantics::cancellation_probe;
		const bool issuing = kind != request || active;
		constexpr auto grid = cancellation_grid;
		std::vector<bool> covered( records.size() );
		std::size_t canceled = 0;
		for ( std::size_t i = 0; i < records.size(); i += width )
		{
			const auto& record = records[ i ];
			// Every multicast recipient must see the same result (or the entire
			// cluster must be absent). Count the returned cluster just once.
			for ( unsigned rank = 1; rank < width; ++rank )
			{
				ASSERT_EQ( record, records[ i + rank ] )
				    << "multicast CTA " << i + rank;
			}
			if ( record.status == sentinel )
			{
				ASSERT_EQ( record, untouched_record )
				    << "partial record at CTA " << i;
				continue;
			}
			for ( unsigned rank = 0; rank < width; ++rank )
			{
				ASSERT_FALSE( covered[ i + rank ] )
				    << "started canceled CTA " << i + rank;
				covered[ i + rank ] = true;
			}
			if ( !issuing )
			{
				ASSERT_EQ( record.status, 0u )
				    << "guarded-off request at CTA " << i;
				continue;
			}
			ASSERT_TRUE( record.status == 1 || record.status == 2 )
			    << "CTA " << i << " status " << record.status << " (3 = timeout)";
			const bool success = record.status == 2;
			if ( kind == is_canceled )
			{
				ASSERT_EQ( record.guarded[ 0 ], active && success ? 1u : 0u )
				    << "CTA " << i;
			}
			if ( !success )
			{
				continue;
			}
			ASSERT_EQ( record.coordinates, record.scalar ) << "CTA " << i;
			const auto& id = record.coordinates;
			ASSERT_LT( id[ 0 ], grid.x );
			ASSERT_LT( id[ 1 ], grid.y );
			ASSERT_LT( id[ 2 ], grid.z );
			ASSERT_EQ( id[ 0 ] % width, 0u );
			if ( kind == vector || kind == x || kind == y || kind == z )
			{
				const unsigned first = kind == y ? 1 : kind == z ? 2 : 0;
				for ( unsigned j = 0; j < ( kind == vector ? 3u : 1u ); ++j )
				{
					ASSERT_EQ( record.guarded[ j ],
					    active ? id[ first + j ] : 0xffffffffu )
					    << "CTA " << i;
				}
			}
			const auto target = ( id[ 2 ] * grid.y + id[ 1 ] ) * grid.x + id[ 0 ];
			for ( unsigned rank = 0; rank < width; ++rank )
			{
				ASSERT_FALSE( covered[ target + rank ] )
				    << "duplicate ownership of CTA " << target + rank;
				covered[ target + rank ] = true;
			}
			++canceled;
		}
		const auto missing = std::ranges::find( covered, false );
		ASSERT_TRUE( missing == covered.end() )
		    << "unclaimed CTA " << missing - covered.begin();
		EXPECT_EQ( canceled != 0, issuing ) << "canceled clusters: " << canceled;
	}

	void run_cancellations( const driver_api& api, CUfunction original, CUfunction emitted,
	    const kerneldec::semantics::form& item )
	{
		constexpr auto grid = cancellation_grid;
		constexpr auto count = grid.x * grid.y * grid.z;
		std::vector<cancellation_record> output( count + 2 );
		const auto bytes = output.size() * sizeof( cancellation_record );
		const allocation device( api, bytes );
		auto pointer = device.pointer() + sizeof( cancellation_record );
		CUdeviceptr unused_input{};
		const auto width = std::max( 1u, item.cluster[ 0 ] );
		// Uniform guards keep the cluster converged and ensure no scheduler
		// choice can starve either guard value of successful cancellations.
		for ( unsigned mode = 0; mode < 3; ++mode )
		{
			for ( std::uint64_t guard = 0; guard < ( mode == 0 ? 1u : 2u ); ++guard )
			{
				SCOPED_TRACE( "mode=" + std::to_string( mode )
				    + " guard=" + std::to_string( guard ) );
				const bool active
				    = mode == 0 || ( mode == 1 ? guard != 0 : guard == 0 );
				for ( const auto function : { original, emitted } )
				{
					SCOPED_TRACE( function == original ? "original PTX"
					                                   : "recompiled PTX" );
					std::fill( output.begin(), output.end(), untouched_record );
					api.check( api.copy_to_device(
					               device.pointer(), output.data(), bytes ),
					    "initialize cancellation records" );
					void* arguments[]{ &unused_input, &pointer, &mode, &guard };
					if ( width > 1 )
					{
						launch_cluster(
						    api, function, grid, {}, { width }, arguments );
					}
					else
					{
						launch( api, function, grid, {}, arguments );
					}
					api.check( api.copy_to_host(
					               output.data(), device.pointer(), bytes ),
					    "read cancellation records" );
					ASSERT_EQ( output.front(), untouched_record );
					ASSERT_EQ( output.back(), untouched_record );
					check_cancellations(
					    std::span( output ).subspan( 1, count ),
					    item.cancellation, width, active );
				}
			}
		}
	}

	void run_generated( const driver_api& api, const module& original, const module& emitted,
	    std::span<const kerneldec::semantics::form> table )
	{
		namespace probes = kerneldec::semantics;
		static_assert( sizeof( probes::input ) == 4 * sizeof( std::uint64_t ) );
		const probes::input input_guard{ probes::output_sentinel, probes::output_sentinel,
		    probes::output_sentinel, probes::output_sentinel };
		std::vector<probes::input> inputs(
		    probes::thread_count + 2 * guard_words, input_guard );
		std::vector<probes::input> inputs_after( inputs.size() );
		std::vector<std::uint64_t> output( probes::thread_count + 2 * guard_words );
		const auto input_bytes = inputs.size() * sizeof( probes::input );
		const auto output_bytes = output.size() * sizeof( std::uint64_t );
		const allocation device_input( api, input_bytes );
		const allocation device_output( api, output_bytes );
		auto input_pointer = device_input.pointer() + guard_words * sizeof( probes::input );
		auto output_pointer
		    = device_output.pointer() + guard_words * sizeof( std::uint64_t );
		alignas( 16 ) std::array payload{ probes::parameter_value, probes::parameter_high };
		const std::span<const probes::input> launch_inputs(
		    inputs.data() + guard_words, probes::thread_count );
		// A 4x2 tile over one input record selects the small allocation class.
		CUtensorMap map;
		bool encoded = false;
		for ( const auto& item : table )
		{
			SCOPED_TRACE( item.name + ": " + item.instruction );
			if ( item.cancellation != probes::cancellation_probe::none )
			{
				run_cancellations( api, original.entry( item.name.c_str() ),
				    emitted.entry( item.name.c_str() ), item );
				continue;
			}
			ASSERT_FALSE( item.boundaries.empty() ) << "missing probe inputs";
			auto launch_grid = probes::grid;
			if ( item.blocks_are_clusters )
			{
				for ( std::size_t axis = 0; axis < launch_grid.size(); ++axis )
				{
					ASSERT_NE( item.cluster[ axis ], 0u );
					ASSERT_EQ( launch_grid[ axis ] % item.cluster[ axis ], 0u );
					launch_grid[ axis ] /= item.cluster[ axis ];
				}
			}
			const dimensions grid{
			    launch_grid[ 0 ], launch_grid[ 1 ], launch_grid[ 2 ] };
			const dimensions block{
			    probes::block[ 0 ], probes::block[ 1 ], probes::block[ 2 ] };
			const auto original_entry = original.entry( item.name.c_str() );
			const auto emitted_entry = emitted.entry( item.name.c_str() );
			std::optional<probe_object> object;
			if ( item.object.kind != probes::resource_kind::none )
			{
				object.emplace( api, item.object );
			}
			payload[ 0 ] = object ? object->handle() : probes::parameter_value;
			if ( item.tensor_map != probes::tensor_map_storage::none && !encoded )
			{
				constexpr cuuint64_t extents[]{ 4, 2 };
				constexpr cuuint64_t row_bytes = 16;
				constexpr cuuint32_t box[]{ 4, 2 };
				constexpr cuuint32_t strides[]{ 1, 1 };
				api.check(
				    api.tensor_map_encode_tiled( &map,
				        CU_TENSOR_MAP_DATA_TYPE_UINT32, 2,
				        reinterpret_cast<void*>( input_pointer ), extents,
				        &row_bytes, box, strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
				        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
				        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE ),
				    "encode read-only tensor map" );
				encoded = true;
			}
			if ( item.tensor_map == probes::tensor_map_storage::constant )
			{
				original.set_tensor_map( map );
				emitted.set_tensor_map( map );
			}
			std::optional<bulk_block> scratch;
			if ( item.bulk_scratch )
			{
				scratch.emplace( api, input_pointer );
				payload[ 0 ] = scratch->pointer();
			}
			auto remaining = std::span( item.boundaries );
			while ( !remaining.empty() )
			{
				const auto batch = remaining.first(
				    std::min( remaining.size(), probes::thread_count ) );
				SCOPED_TRACE( "first input="
				    + std::to_string( item.boundaries.size() - remaining.size() ) );
				for ( std::size_t index = 0; index < probes::thread_count; ++index )
				{
					inputs[ index + guard_words ]
					    = batch[ index % batch.size() ];
				}
				remaining = remaining.subspan( batch.size() );
				api.check( api.copy_to_device(
				               device_input.pointer(), inputs.data(), input_bytes ),
				    "initialize generated input and guards" );
				for ( unsigned mode = 0; mode < 3; ++mode )
				{
					SCOPED_TRACE( "guard mode=" + std::to_string( mode ) );
					std::vector<std::uint64_t> original_output;
					for ( const auto function :
					    { original_entry, emitted_entry } )
					{
						SCOPED_TRACE( function == original_entry
						        ? "original PTX"
						        : "recompiled PTX" );
						std::fill( output.begin(), output.end(),
						    probes::output_sentinel );
						api.check(
						    api.copy_to_device( device_output.pointer(),
						        output.data(), output_bytes ),
						    "initialize generated output and guards" );
						if ( object && item.object_reference )
						{
							object->reset();
						}
						if ( scratch )
						{
							scratch->reset();
						}
						void* arguments[]{ &input_pointer, &output_pointer,
						    &mode,
						    item.tensor_map
						            == probes::tensor_map_storage::parameter
						        ? static_cast<void*>( &map )
						        : payload.data() };
						if ( item.cluster[ 0 ] != 0
						    && !item.blocks_are_clusters )
						{
							launch_cluster( api, function, grid, block,
							    { item.cluster[ 0 ], item.cluster[ 1 ],
							        item.cluster[ 2 ] },
							    arguments );
						}
						else
						{
							launch(
							    api, function, grid, block, arguments );
						}
						api.check(
						    api.copy_to_host( output.data(),
						        device_output.pointer(), output_bytes ),
						    "read generated output and guards" );
						api.check(
						    api.copy_to_host( inputs_after.data(),
						        device_input.pointer(), input_bytes ),
						    "read generated input and guards" );
						EXPECT_EQ( inputs_after, inputs )
						    << "generated input or input guards changed";
						if ( object && item.object_reference )
						{
							const auto contents = object->read();
							const auto expected = item.object_reference(
							    item, launch_inputs, mode );
							ASSERT_EQ(
							    contents.size(), expected.size() );
							const auto mismatch = std::ranges::mismatch(
							    contents, expected )
							                          .in1;
							EXPECT_TRUE( mismatch == contents.end() )
							    << "surface byte "
							    << ( mismatch - contents.begin() )
							    << " is "
							    << static_cast<unsigned>( *mismatch )
							    << ", expected "
							    << static_cast<unsigned>(
							           expected[ static_cast<
							               std::size_t>( mismatch
							               - contents.begin() ) ] );
						}
						for ( std::size_t index = 0; index < output.size();
						    ++index )
						{
							const bool outside = index < guard_words
							    || index >= guard_words
							            + probes::thread_count;
							const auto mask = outside
							    ? ~std::uint64_t{}
							    : probes::comparison_mask( item );
							const auto expected = outside
							    ? probes::output_sentinel
							    : item.reference( item, launch_inputs,
							          index - guard_words, mode );
							EXPECT_EQ( output[ index ] & mask,
							    expected & mask )
							    << "word=" << index;
							if ( !outside
							    && item.preserved_output_bits != 0 )
							{
								EXPECT_EQ( output[ index ]
								        & item
								            .preserved_output_bits,
								    probes::output_sentinel
								        & item
								            .preserved_output_bits )
								    << "partial store changed "
								       "adjacent "
								       "bytes, word="
								    << index;
							}
							if ( !original_output.empty() )
							{
								EXPECT_EQ( output[ index ] & mask,
								    original_output[ index ]
								        & mask )
								    << "differential mismatch, "
								       "word="
								    << index;
							}
						}
						if ( original_output.empty() )
						{
							original_output = output;
						}
					}
				}
			}
		}
		std::cout << "[ CUDA     ] Executed " << table.size()
		          << " generated forms, each unguarded, @p and @!p, with boundary inputs\n";
	}

	std::size_t check_generated( const driver_api& api, CUdevice device )
	{
		namespace probes = kerneldec::semantics;
		int major = 0;
		int minor = 0;
		api.check( api.device_get_attribute(
		               &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device ),
		    "cuDeviceGetAttribute" );
		api.check( api.device_get_attribute(
		               &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device ),
		    "cuDeviceGetAttribute" );
		const auto capability = static_cast<unsigned>( major * 10 + minor );
		std::size_t executed = 0;
		for ( const auto& shard : probes::probe_modules( probes::forms() ) )
		{
			SCOPED_TRACE( shard.stem );
			if ( shard.legacy_warp() && !KERNELDEC_HAS_LEGACY_NVCC )
			{
				std::cout << "[ CUDA     ] Not executing " << shard.stem << " ("
				          << shard.forms.size()
				          << " forms): set KERNELDEC_LEGACY_NVCC to an NVCC "
				             "supporting compute_60\n";
				continue;
			}
			if ( shard.doc_derived )
			{
				std::cout
				    << "[ CUDA     ] Not executing " << shard.stem << " ("
				    << shard.forms.size()
				    << " forms): compile-only doc-derived module for sm_"
				    << probes::target_name( shard.target, shard.target_variant )
				    << ", checked by cuda_compile_emitted\n";
				continue;
			}
			if ( !probes::runs_on( shard, capability ) )
			{
				std::cout << "[ CUDA     ] Not executing " << shard.stem << " ("
				          << shard.forms.size() << " forms): device is sm_"
				          << capability << '\n';
				continue;
			}
			std::cout << "[ CUDA     ] Running " << shard.stem << std::endl;
			const auto base = std::string( KERNELDEC_PROBE_DIR ) + "/" + shard.stem;
			const module original( api, ( base + ".ptx" ).c_str() );
			const module emitted( api, ( base + ".decompiled.ptx" ).c_str() );
			run_generated( api, original, emitted, shard.forms );
			executed += shard.forms.size();
		}
		return executed;
	}

	TEST( CudaDifferential, SupportedFixtures )
	{
		const driver_api api;
		if ( !api.library.available() )
		{
			GTEST_SKIP() << "CUDA driver library unavailable (nvcuda.dll / "
			                "libcuda.so.1); no GPU execution";
		}
		const auto initialized = api.init( 0 );
		if ( initialized == CUDA_ERROR_NO_DEVICE || initialized == CUDA_ERROR_STUB_LIBRARY )
		{
			GTEST_SKIP()
			    << "CUDA driver/device unavailable: " << api.describe( initialized )
			    << "; no GPU execution";
		}
		api.check( initialized, "cuInit" );
		int count = 0;
		const auto counted = api.device_get_count( &count );
		if ( counted == CUDA_ERROR_NO_DEVICE || ( counted == CUDA_SUCCESS && count == 0 ) )
		{
			GTEST_SKIP() << "No CUDA device available; no GPU execution";
		}
		api.check( counted, "cuDeviceGetCount" );
		CUdevice device = 0;
		api.check( api.device_get( &device, 0 ), "cuDeviceGet" );
		std::array<char, 256> name{};
		api.check(
		    api.device_get_name( name.data(), static_cast<int>( name.size() ), device ),
		    "cuDeviceGetName" );
		RecordProperty( "cuda_device", name.data() );
		std::cout << "[ CUDA     ] Device: " << name.data() << '\n';
		const context current( api, device );
		struct fixture
		{
			const char* name;
			const char* original;
			const char* recompiled;
			void ( *check )( const driver_api&, const module&, const module& );
		};
		const std::array fixtures{
		    fixture{ "vector_add_u32", KERNELDEC_VECTOR_ADD_U32_ORIGINAL_PTX,
		        KERNELDEC_VECTOR_ADD_U32_RECOMPILED_PTX, check_vectors<workload::add> },
		    fixture{ "legacy_storage", KERNELDEC_LEGACY_STORAGE_ORIGINAL_PTX,
		        KERNELDEC_LEGACY_STORAGE_RECOMPILED_PTX, check_vectors<workload::add> },
		    fixture{ "cutlass_mma", KERNELDEC_CUTLASS_MMA_ORIGINAL_PTX,
		        KERNELDEC_CUTLASS_MMA_RECOMPILED_PTX, check_vectors<workload::mma> },
		    fixture{ "cub_block_scan", KERNELDEC_CUB_BLOCK_SCAN_ORIGINAL_PTX,
		        KERNELDEC_CUB_BLOCK_SCAN_RECOMPILED_PTX, check_vectors<workload::scan> },
		    fixture{ "thrust_transform", KERNELDEC_THRUST_TRANSFORM_ORIGINAL_PTX,
		        KERNELDEC_THRUST_TRANSFORM_RECOMPILED_PTX,
		        check_vectors<workload::transform> },
		    fixture{ "triton_masked", KERNELDEC_TRITON_MASKED_ORIGINAL_PTX,
		        KERNELDEC_TRITON_MASKED_RECOMPILED_PTX, check_vectors<workload::masked> },
		    fixture{ "loop_shapes", KERNELDEC_LOOP_SHAPES_ORIGINAL_PTX,
		        KERNELDEC_LOOP_SHAPES_RECOMPILED_PTX, check_vectors<workload::loops> },
		    fixture{ "block_reduce_mix", KERNELDEC_BLOCK_REDUCE_MIX_ORIGINAL_PTX,
		        KERNELDEC_BLOCK_REDUCE_MIX_RECOMPILED_PTX, check_block_reduce_mix },
		    fixture{ "lineinfo_calls", KERNELDEC_LINEINFO_CALLS_ORIGINAL_PTX,
		        KERNELDEC_LINEINFO_CALLS_RECOMPILED_PTX, check_lineinfo_calls },
		    fixture{ "struct_params", KERNELDEC_STRUCT_PARAMS_ORIGINAL_PTX,
		        KERNELDEC_STRUCT_PARAMS_RECOMPILED_PTX, check_struct_params },
		    fixture{ "struct_calls", KERNELDEC_STRUCT_CALLS_ORIGINAL_PTX,
		        KERNELDEC_STRUCT_CALLS_RECOMPILED_PTX, check_struct_calls },
		    fixture{ "semantics_probe", KERNELDEC_SEMANTICS_PROBE_ORIGINAL_PTX,
		        KERNELDEC_SEMANTICS_PROBE_RECOMPILED_PTX, check_semantics },
		};
		for ( const auto& fixture : fixtures )
		{
			SCOPED_TRACE( fixture.name );
			const module original( api, fixture.original );
			const module emitted( api, fixture.recompiled );
			fixture.check( api, original, emitted );
			std::cout << "[ CUDA     ] Executed original and emitted fixture: "
			          << fixture.name << '\n';
		}
		const auto executed = check_generated( api, device );
		for ( const auto* library : { KERNELDEC_LINKED_MODULE_LIBRARY_ORIGINAL_PTX,
		          KERNELDEC_LINKED_MODULE_LIBRARY_RECOMPILED_PTX } )
		{
			SCOPED_TRACE( library );
			const std::array original_files{
			    KERNELDEC_LINKED_MODULE_ORIGINAL_PTX, library };
			const std::array emitted_files{
			    KERNELDEC_LINKED_MODULE_RECOMPILED_PTX, library };
			const module original(
			    api, std::span<const char* const>( original_files ) );
			const module emitted( api, std::span<const char* const>( emitted_files ) );
			check_linked_module( api, original, emitted );
			std::cout << "[ CUDA     ] Executed original and emitted linked_module "
			             "with library: "
			          << library << '\n';
		}
		std::cout << "[ CUDA     ] Executed original and emitted generated probe modules\n";
		RecordProperty( "cuda_executed_cases", 20 + static_cast<int>( executed * 3 ) );
	}
}
