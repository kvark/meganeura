; ModuleID = 'stride.cpp'
source_filename = "stride.cpp"
target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spir64-unknown-unknown"

%"class.sycl::_V1::range" = type { %"class.sycl::_V1::detail::array" }
%"class.sycl::_V1::detail::array" = type { [1 x i64] }
%class.anon = type <{ ptr addrspace(4), float, [4 x i8] }>

$_ZTSN4sycl3_V16detail18RoundedRangeKernelINS0_4itemILi1ELb1EEELi1EZNS0_7handler4fillIfEEvPvRKT_mEUlNS0_2idILi1EEEE_EE = comdat any

$_ZTSZN4sycl3_V17handler4fillIfEEvPvRKT_mEUlNS0_2idILi1EEEE_ = comdat any

$_ZTS7ProductILb1EE = comdat any

$_ZTS7ProductILb0EE = comdat any

; Function Attrs: convergent mustprogress norecurse nounwind
define weak_odr dso_local spir_kernel void @_ZTSN4sycl3_V16detail18RoundedRangeKernelINS0_4itemILi1ELb1EEELi1EZNS0_7handler4fillIfEEvPvRKT_mEUlNS0_2idILi1EEEE_EE(ptr noundef byval(%"class.sycl::_V1::range") align 8 %0, ptr noundef byval(%class.anon) align 8 %1) local_unnamed_addr #0 comdat !sycl_fixed_targets !10 !sycl_kernel_omit_args !11 {
  %3 = load i64, ptr %0, align 8
  %4 = load ptr addrspace(4), ptr %1, align 8, !tbaa !12
  %5 = getelementptr inbounds i8, ptr %1, i64 8
  %6 = load float, ptr %5, align 8, !tbaa !14
  %7 = tail call spir_func noundef i64 @_Z33__spirv_BuiltInGlobalInvocationIdi(i32 noundef 0) #4
  %8 = tail call spir_func noundef i64 @_Z25__spirv_BuiltInGlobalSizei(i32 noundef 0) #4
  %9 = icmp uge i64 %7, %3
  br label %10

10:                                               ; preds = %13, %2
  %11 = phi i1 [ false, %2 ], [ %14, %13 ]
  %12 = phi i1 [ true, %2 ], [ false, %13 ]
  br i1 %12, label %13, label %15

13:                                               ; preds = %10
  %14 = select i1 %9, i1 true, i1 %11
  br label %10, !llvm.loop !16

15:                                               ; preds = %10, %27
  %16 = phi i64 [ %28, %27 ], [ %7, %10 ]
  %17 = phi i1 [ %29, %27 ], [ %11, %10 ]
  br i1 %17, label %30, label %18

18:                                               ; preds = %15
  %19 = icmp ult i64 %16, 2147483648
  tail call void @llvm.assume(i1 %19)
  %20 = getelementptr inbounds nuw [4 x i8], ptr addrspace(4) %4, i64 %16
  store float %6, ptr addrspace(4) %20, align 4, !tbaa !14
  br label %21

21:                                               ; preds = %24, %18
  %22 = phi i64 [ %16, %18 ], [ %7, %24 ]
  %23 = phi i1 [ true, %18 ], [ false, %24 ]
  br i1 %23, label %24, label %27

24:                                               ; preds = %21
  %25 = add i64 %22, %8
  %26 = icmp ult i64 %25, %3
  br i1 %26, label %27, label %21, !llvm.loop !18

27:                                               ; preds = %24, %21
  %28 = phi i64 [ %25, %24 ], [ %22, %21 ]
  %29 = xor i1 %23, true
  br label %15, !llvm.loop !19

30:                                               ; preds = %15
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write)
declare void @llvm.assume(i1 noundef) #1

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(none)
declare dso_local spir_func noundef i64 @_Z33__spirv_BuiltInGlobalInvocationIdi(i32 noundef) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(none)
declare dso_local spir_func noundef i64 @_Z25__spirv_BuiltInGlobalSizei(i32 noundef) local_unnamed_addr #2

; Function Attrs: convergent mustprogress norecurse nounwind
define weak_odr dso_local spir_kernel void @_ZTSZN4sycl3_V17handler4fillIfEEvPvRKT_mEUlNS0_2idILi1EEEE_(ptr addrspace(1) noundef %0, float noundef %1) local_unnamed_addr #0 comdat !sycl_fixed_targets !10 !sycl_kernel_omit_args !11 {
  %3 = tail call spir_func noundef i64 @_Z33__spirv_BuiltInGlobalInvocationIdi(i32 noundef 0) #4
  %4 = icmp ult i64 %3, 2147483648
  tail call void @llvm.assume(i1 %4)
  %5 = getelementptr inbounds [4 x i8], ptr addrspace(1) %0, i64 %3
  store float %1, ptr addrspace(1) %5, align 4, !tbaa !14
  ret void
}

; Function Attrs: convergent mustprogress norecurse nounwind
define weak_odr dso_local spir_kernel void @_ZTS7ProductILb1EE(ptr addrspace(1) noundef align 2 %0, ptr addrspace(1) noundef align 2 %1, ptr addrspace(1) noundef align 4 %2) local_unnamed_addr #0 comdat !intel_reqd_sub_group_size !20 !sycl_used_aspects !21 !sycl_fixed_targets !10 !sycl_joint_matrix !23 !sycl_joint_matrix_mad !24 !sycl_kernel_omit_args !25 {
  %4 = addrspacecast ptr addrspace(1) %0 to ptr addrspace(4)
  %5 = addrspacecast ptr addrspace(1) %1 to ptr addrspace(4)
  %6 = addrspacecast ptr addrspace(1) %2 to ptr addrspace(4)
  %7 = tail call spir_func noundef i64 @_Z26__spirv_BuiltInWorkgroupIdi(i32 noundef 1) #4
  %8 = icmp ult i64 %7, 2147483648
  tail call void @llvm.assume(i1 %8)
  %9 = tail call spir_func noundef i64 @_Z26__spirv_BuiltInWorkgroupIdi(i32 noundef 0) #4
  %10 = icmp ult i64 %9, 2147483648
  tail call void @llvm.assume(i1 %10)
  %11 = shl nuw nsw i64 %9, 4
  %12 = tail call spir_func noundef ptr addrspace(1) @_Z41__spirv_GenericCastToPtrExplicit_ToGlobalPvi(ptr addrspace(4) noundef %4, i32 noundef 5) #4
  %13 = tail call spir_func noundef ptr addrspace(1) @_Z41__spirv_GenericCastToPtrExplicit_ToGlobalPvi(ptr addrspace(4) noundef %5, i32 noundef 5) #4
  %14 = tail call spir_func noundef ptr addrspace(1) @_Z41__spirv_GenericCastToPtrExplicit_ToGlobalPvi(ptr addrspace(4) noundef %6, i32 noundef 5) #4
  %15 = tail call spir_func noundef target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) @_Z26__spirv_CompositeConstructIffLm8ELm16ELN5__spv9MatrixUseE2ELNS0_12MatrixLayoutE3ELNS0_5Scope4FlagE3EEPNS0_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEET_(float noundef 0.000000e+00) #5
  %16 = shl nuw nsw i64 %7, 14
  %17 = getelementptr inbounds nuw i8, ptr addrspace(1) %12, i64 %16
  %18 = getelementptr inbounds nuw [2 x i8], ptr addrspace(1) %13, i64 %11
  br label %19

19:                                               ; preds = %23, %3
  %20 = phi target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) [ %15, %3 ], [ %31, %23 ]
  %21 = phi i32 [ 0, %3 ], [ %32, %23 ]
  %22 = icmp samesign ult i32 %21, 1024
  br i1 %22, label %23, label %33

23:                                               ; preds = %19
  %24 = zext nneg i32 %21 to i64
  %25 = getelementptr inbounds nuw [2 x i8], ptr addrspace(1) %17, i64 %24
  %26 = tail call spir_func noundef target("spirv.CooperativeMatrixKHR", half, 3, 8, 16, 0) @_Z32__spirv_CooperativeMatrixLoadKHRIU3AS1N4sycl3_V16detail9half_impl4halfES4_Lm8ELm16ELN5__spv9MatrixUseE0ELNS6_12MatrixLayoutE0ELNS6_5Scope4FlagE3EEPNS6_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEEPT_S8_mi(ptr addrspace(1) noundef %25, i32 noundef 0, i64 noundef 1024, i32 noundef 0) #5
  %27 = shl nuw nsw i32 %21, 10
  %28 = zext nneg i32 %27 to i64
  %29 = getelementptr inbounds nuw [2 x i8], ptr addrspace(1) %18, i64 %28
  %30 = tail call spir_func noundef target("spirv.CooperativeMatrixKHR", half, 3, 16, 16, 1) @_Z32__spirv_CooperativeMatrixLoadKHRIU3AS1N4sycl3_V16detail9half_impl4halfES4_Lm16ELm16ELN5__spv9MatrixUseE1ELNS6_12MatrixLayoutE0ELNS6_5Scope4FlagE3EEPNS6_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEEPT_S8_mi(ptr addrspace(1) noundef %29, i32 noundef 0, i64 noundef 1024, i32 noundef 0) #5
  %31 = tail call spir_func noundef target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) @_Z34__spirv_CooperativeMatrixMulAddKHRIN4sycl3_V16detail9half_impl4halfES4_ffLm8ELm16ELm16ELN5__spv9MatrixUseE0ELS6_1ELS6_2ELNS5_12MatrixLayoutE0ELS7_0ELS7_0ELNS5_5Scope4FlagE3EEPNS5_28__spirv_CooperativeMatrixKHRIT2_XT12_EXT3_EXT5_EXT8_EEEPNSA_IT_XT12_EXT3_EXT4_EXT6_EEEPNSA_IT0_XT12_EXT4_EXT5_EXT7_EEEPNSA_IT1_XT12_EXT3_EXT5_EXT8_EEEm(target("spirv.CooperativeMatrixKHR", half, 3, 8, 16, 0) noundef %26, target("spirv.CooperativeMatrixKHR", half, 3, 16, 16, 1) noundef %30, target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) noundef %20, i64 noundef 0) #5
  %32 = add nuw nsw i32 %21, 16
  br label %19, !llvm.loop !26

33:                                               ; preds = %19
  %34 = shl nuw nsw i64 %7, 15
  %35 = getelementptr inbounds nuw i8, ptr addrspace(1) %14, i64 %34
  %36 = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %35, i64 %11
  tail call spir_func void @_Z33__spirv_CooperativeMatrixStoreKHRIU3AS1ffLm8ELm16ELN5__spv9MatrixUseE2ELNS1_12MatrixLayoutE3ELNS1_5Scope4FlagE3EEvPT_PNS1_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEES3_mi(ptr addrspace(1) noundef %36, target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) noundef %20, i32 noundef 0, i64 noundef 1024, i32 noundef 0) #5
  ret void
}

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(none)
declare dso_local spir_func noundef i64 @_Z26__spirv_BuiltInWorkgroupIdi(i32 noundef) local_unnamed_addr #2

; Function Attrs: convergent mustprogress nofree nounwind willreturn memory(none)
declare dso_local spir_func noundef ptr addrspace(1) @_Z41__spirv_GenericCastToPtrExplicit_ToGlobalPvi(ptr addrspace(4) noundef, i32 noundef) local_unnamed_addr #2

; Function Attrs: convergent nounwind
declare dso_local spir_func noundef target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) @_Z26__spirv_CompositeConstructIffLm8ELm16ELN5__spv9MatrixUseE2ELNS0_12MatrixLayoutE3ELNS0_5Scope4FlagE3EEPNS0_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEET_(float noundef) local_unnamed_addr #3

; Function Attrs: convergent nounwind
declare dso_local spir_func noundef target("spirv.CooperativeMatrixKHR", half, 3, 8, 16, 0) @_Z32__spirv_CooperativeMatrixLoadKHRIU3AS1N4sycl3_V16detail9half_impl4halfES4_Lm8ELm16ELN5__spv9MatrixUseE0ELNS6_12MatrixLayoutE0ELNS6_5Scope4FlagE3EEPNS6_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEEPT_S8_mi(ptr addrspace(1) noundef, i32 noundef, i64 noundef, i32 noundef) local_unnamed_addr #3

; Function Attrs: convergent nounwind
declare dso_local spir_func noundef target("spirv.CooperativeMatrixKHR", half, 3, 16, 16, 1) @_Z32__spirv_CooperativeMatrixLoadKHRIU3AS1N4sycl3_V16detail9half_impl4halfES4_Lm16ELm16ELN5__spv9MatrixUseE1ELNS6_12MatrixLayoutE0ELNS6_5Scope4FlagE3EEPNS6_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEEPT_S8_mi(ptr addrspace(1) noundef, i32 noundef, i64 noundef, i32 noundef) local_unnamed_addr #3

; Function Attrs: convergent nounwind
declare dso_local spir_func noundef target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) @_Z34__spirv_CooperativeMatrixMulAddKHRIN4sycl3_V16detail9half_impl4halfES4_ffLm8ELm16ELm16ELN5__spv9MatrixUseE0ELS6_1ELS6_2ELNS5_12MatrixLayoutE0ELS7_0ELS7_0ELNS5_5Scope4FlagE3EEPNS5_28__spirv_CooperativeMatrixKHRIT2_XT12_EXT3_EXT5_EXT8_EEEPNSA_IT_XT12_EXT3_EXT4_EXT6_EEEPNSA_IT0_XT12_EXT4_EXT5_EXT7_EEEPNSA_IT1_XT12_EXT3_EXT5_EXT8_EEEm(target("spirv.CooperativeMatrixKHR", half, 3, 8, 16, 0) noundef, target("spirv.CooperativeMatrixKHR", half, 3, 16, 16, 1) noundef, target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) noundef, i64 noundef) local_unnamed_addr #3

; Function Attrs: convergent nounwind
declare dso_local spir_func void @_Z33__spirv_CooperativeMatrixStoreKHRIU3AS1ffLm8ELm16ELN5__spv9MatrixUseE2ELNS1_12MatrixLayoutE3ELNS1_5Scope4FlagE3EEvPT_PNS1_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEES3_mi(ptr addrspace(1) noundef, target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) noundef, i32 noundef, i64 noundef, i32 noundef) local_unnamed_addr #3

; Function Attrs: convergent mustprogress norecurse nounwind
define weak_odr dso_local spir_kernel void @_ZTS7ProductILb0EE(ptr addrspace(1) noundef align 2 %0, ptr addrspace(1) noundef align 2 %1, ptr addrspace(1) noundef align 4 %2, i32 noundef %3) local_unnamed_addr #0 comdat !intel_reqd_sub_group_size !20 !sycl_used_aspects !21 !sycl_fixed_targets !10 !sycl_joint_matrix !23 !sycl_joint_matrix_mad !24 !sycl_kernel_omit_args !27 {
  %5 = addrspacecast ptr addrspace(1) %0 to ptr addrspace(4)
  %6 = addrspacecast ptr addrspace(1) %1 to ptr addrspace(4)
  %7 = addrspacecast ptr addrspace(1) %2 to ptr addrspace(4)
  %8 = tail call spir_func noundef i64 @_Z26__spirv_BuiltInWorkgroupIdi(i32 noundef 1) #4
  %9 = icmp ult i64 %8, 2147483648
  tail call void @llvm.assume(i1 %9)
  %10 = tail call spir_func noundef i64 @_Z26__spirv_BuiltInWorkgroupIdi(i32 noundef 0) #4
  %11 = icmp ult i64 %10, 2147483648
  tail call void @llvm.assume(i1 %11)
  %12 = shl nuw nsw i64 %10, 4
  %13 = tail call spir_func noundef ptr addrspace(1) @_Z41__spirv_GenericCastToPtrExplicit_ToGlobalPvi(ptr addrspace(4) noundef %5, i32 noundef 5) #4
  %14 = tail call spir_func noundef ptr addrspace(1) @_Z41__spirv_GenericCastToPtrExplicit_ToGlobalPvi(ptr addrspace(4) noundef %6, i32 noundef 5) #4
  %15 = tail call spir_func noundef ptr addrspace(1) @_Z41__spirv_GenericCastToPtrExplicit_ToGlobalPvi(ptr addrspace(4) noundef %7, i32 noundef 5) #4
  %16 = tail call spir_func noundef target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) @_Z26__spirv_CompositeConstructIffLm8ELm16ELN5__spv9MatrixUseE2ELNS0_12MatrixLayoutE3ELNS0_5Scope4FlagE3EEPNS0_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEET_(float noundef 0.000000e+00) #5
  %17 = shl nuw nsw i64 %8, 14
  %18 = getelementptr inbounds nuw i8, ptr addrspace(1) %13, i64 %17
  %19 = getelementptr inbounds nuw [2 x i8], ptr addrspace(1) %14, i64 %12
  %20 = sext i32 %3 to i64
  br label %21

21:                                               ; preds = %25, %4
  %22 = phi target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) [ %16, %4 ], [ %33, %25 ]
  %23 = phi i32 [ 0, %4 ], [ %34, %25 ]
  %24 = icmp samesign ult i32 %23, 1024
  br i1 %24, label %25, label %35

25:                                               ; preds = %21
  %26 = zext nneg i32 %23 to i64
  %27 = getelementptr inbounds nuw [2 x i8], ptr addrspace(1) %18, i64 %26
  %28 = tail call spir_func noundef target("spirv.CooperativeMatrixKHR", half, 3, 8, 16, 0) @_Z32__spirv_CooperativeMatrixLoadKHRIU3AS1N4sycl3_V16detail9half_impl4halfES4_Lm8ELm16ELN5__spv9MatrixUseE0ELNS6_12MatrixLayoutE0ELNS6_5Scope4FlagE3EEPNS6_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEEPT_S8_mi(ptr addrspace(1) noundef %27, i32 noundef 0, i64 noundef 1024, i32 noundef 0) #5
  %29 = shl nuw nsw i32 %23, 10
  %30 = zext nneg i32 %29 to i64
  %31 = getelementptr inbounds nuw [2 x i8], ptr addrspace(1) %19, i64 %30
  %32 = tail call spir_func noundef target("spirv.CooperativeMatrixKHR", half, 3, 16, 16, 1) @_Z32__spirv_CooperativeMatrixLoadKHRIU3AS1N4sycl3_V16detail9half_impl4halfES4_Lm16ELm16ELN5__spv9MatrixUseE1ELNS6_12MatrixLayoutE0ELNS6_5Scope4FlagE3EEPNS6_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEEPT_S8_mi(ptr addrspace(1) noundef %31, i32 noundef 0, i64 noundef %20, i32 noundef 0) #5
  %33 = tail call spir_func noundef target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) @_Z34__spirv_CooperativeMatrixMulAddKHRIN4sycl3_V16detail9half_impl4halfES4_ffLm8ELm16ELm16ELN5__spv9MatrixUseE0ELS6_1ELS6_2ELNS5_12MatrixLayoutE0ELS7_0ELS7_0ELNS5_5Scope4FlagE3EEPNS5_28__spirv_CooperativeMatrixKHRIT2_XT12_EXT3_EXT5_EXT8_EEEPNSA_IT_XT12_EXT3_EXT4_EXT6_EEEPNSA_IT0_XT12_EXT4_EXT5_EXT7_EEEPNSA_IT1_XT12_EXT3_EXT5_EXT8_EEEm(target("spirv.CooperativeMatrixKHR", half, 3, 8, 16, 0) noundef %28, target("spirv.CooperativeMatrixKHR", half, 3, 16, 16, 1) noundef %32, target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) noundef %22, i64 noundef 0) #5
  %34 = add nuw nsw i32 %23, 16
  br label %21, !llvm.loop !28

35:                                               ; preds = %21
  %36 = shl nuw nsw i64 %8, 15
  %37 = getelementptr inbounds nuw i8, ptr addrspace(1) %15, i64 %36
  %38 = getelementptr inbounds nuw [4 x i8], ptr addrspace(1) %37, i64 %12
  tail call spir_func void @_Z33__spirv_CooperativeMatrixStoreKHRIU3AS1ffLm8ELm16ELN5__spv9MatrixUseE2ELNS1_12MatrixLayoutE3ELNS1_5Scope4FlagE3EEvPT_PNS1_28__spirv_CooperativeMatrixKHRIT0_XT5_EXT1_EXT2_EXT3_EEES3_mi(ptr addrspace(1) noundef %38, target("spirv.CooperativeMatrixKHR", float, 3, 8, 16, 2) noundef %22, i32 noundef 0, i64 noundef 1024, i32 noundef 0) #5
  ret void
}

declare dso_local spir_func i32 @_Z18__spirv_ocl_printfPU3AS2Kcz(ptr addrspace(2), ...)

attributes #0 = { convergent mustprogress norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "sycl-module-id"="stride.cpp" "sycl-optlevel"="2" "uniform-work-group-size" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: write) }
attributes #2 = { convergent mustprogress nofree nounwind willreturn memory(none) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "uniform-work-group-size" }
attributes #3 = { convergent nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "uniform-work-group-size" }
attributes #4 = { convergent nounwind willreturn memory(none) "uniform-work-group-size" }
attributes #5 = { convergent nounwind "uniform-work-group-size" }

!llvm.module.flags = !{!0, !1}
!opencl.spir.version = !{!2}
!spirv.Source = !{!3}
!llvm.ident = !{!4}
!llvm.errno.tbaa = !{!5}

!0 = !{i32 1, !"sycl-device", i32 1}
!1 = !{i32 7, !"frame-pointer", i32 2}
!2 = !{i32 1, i32 2}
!3 = !{i32 4, i32 100000}
!4 = !{!"clang version 23.1.1 (https://github.com/intel/llvm 5680988bb38bd45f13081394fba43588c5f5e395)"}
!5 = !{!6, !7, i64 0}
!6 = !{!"__libc_errno", !7, i64 0}
!7 = !{!"int", !8, i64 0}
!8 = !{!"omnipotent char", !9, i64 0}
!9 = !{!"Simple C++ TBAA"}
!10 = !{}
!11 = !{i1 false, i1 false}
!12 = !{!13, !13, i64 0}
!13 = !{!"any pointer", !8, i64 0}
!14 = !{!15, !15, i64 0}
!15 = !{!"float", !8, i64 0}
!16 = distinct !{!16, !17}
!17 = !{!"llvm.loop.mustprogress"}
!18 = distinct !{!18, !17}
!19 = distinct !{!19, !17}
!20 = !{i32 16}
!21 = !{!22}
!22 = !{!"fp16", i32 5}
!23 = !{!"matrix_type::fp16,use::a,8,16;matrix_type::fp16,use::b,16,16;matrix_type::fp32,use::accumulator,8,16"}
!24 = !{!"matrix_type::fp16,matrix_type::fp16,matrix_type::fp32,matrix_type::fp32,8,16,16"}
!25 = !{i1 false, i1 false, i1 false, i1 true}
!26 = distinct !{!26, !17}
!27 = !{i1 false, i1 false, i1 false, i1 false}
!28 = distinct !{!28, !17}
