/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hccl_aicpu_interface.h"

#include <sstream>
#include "common/aicpu_hccl_common.h"
#include "common/aicpu_hccl_def.h"
#include "common/aicpu_sqe_context.h"
#include "profiling_manager_device.h"
#include "framework/aicpu_hccl_process.h"
#include "utils/hccl_aicpu_utils.h"
#include "framework/aicpu_communicator.h"
#include "utils/aicpu_hdc_utils.h"

extern "C" {
__attribute__((visibility("default"))) uint32_t RunAicpuKfcResInitV2(void *args)
{
    if (args == nullptr) {
        HCCL_ERROR("args is null.");
        return HCCL_E_PARA;
    }

    KFCResInitTask *ctxArgs = reinterpret_cast<KFCResInitTask *>(args);
    HCCL_INFO("RunAicpuKfcResInitV2 isCustom %u, context %#llx", ctxArgs->isCustom, ctxArgs->context);
    if (ctxArgs->context == 0) {    // for OneSideComm
        CHK_RET(hrtSetWorkModeAicpu(true));
        HCCL_INFO("RunAicpuKfcResInitV2 done as context is null, set aicpu work mode");
        return HCCL_SUCCESS;
    }
    return AicpuHcclProcess::AicpuRpcResInitV2(reinterpret_cast<HcclOpResParam *>(ctxArgs->context),
        ctxArgs->isCustom);
}

__attribute__((visibility("default"))) uint32_t RunAicpuRpcSrvLaunchV2(void *args)
{
    if (args == nullptr) {
        HCCL_ERROR("RunAicpuRpcSrvLaunchV2 args is null.");
        return HCCL_E_PARA;
    }

    KFCTaskComm *task = reinterpret_cast<KFCTaskComm *>(args);
    OpTilingData *tilingData = reinterpret_cast<OpTilingData *>(reinterpret_cast<std::uintptr_t>(task) + sizeof(u64));
    if (tilingData == nullptr) {
        HCCL_ERROR("RunAicpuRpcSrvLaunchV2 tilingData args is null.");
        return HCCL_E_PARA;
    }

    const HcclCMDType opType = static_cast<HcclCMDType>(tilingData->opType);
    if ((opType == HcclCMDType::HCCL_CMD_BATCH_GET) || (opType == HcclCMDType::HCCL_CMD_BATCH_PUT)) {
        return AicpuHcclProcess::HandleOneSideService(tilingData);
    }

    HcclOpResParam *commParam = reinterpret_cast<HcclOpResParam *>(task->context);
    if (commParam == nullptr) {
        HCCL_ERROR("RunAicpuRpcSrvLaunchV2 context args is null.");
        return HCCL_E_PARA;
    }
    HCCL_INFO("RunAicpuRpcSrvLaunchV2 KFCTask task %p, context %p, tilingData %p", task, commParam, tilingData);

    std::string group = commParam->hcomId;
    hccl::HcclCommAicpu *hcclCommAicpu = AicpuHcclProcess::AicpuGetCommbyGroup(group);
    if (hcclCommAicpu == nullptr) {
        HCCL_ERROR("RunAicpuRpcSrvLaunchV2 get Hcclcomm error group[%s], tag[%s]", commParam->hcomId, tilingData->tag);
        return HCCL_E_INTERNAL;
    }
    HCCL_INFO("[RunAicpuRpcSrvLaunchV2] isZeroCopy [%d], workflowMode[%d]", tilingData->isZeroCopy, tilingData->workflowMode);
    hcclCommAicpu->SetZeroCopyEnable(tilingData->isZeroCopy);
    DfxExtendInfo* dfxInfo = hcclCommAicpu->GetDfxExtendInfo();
    if ((dfxInfo->cqeStatus != dfx::CqeStatus::kDefault) ||
        (dfxInfo->pollStatus == PollStatus::kStopAsException)) {
        AicpuHcclProcess::AicpuReleaseCommbyGroup(group);
        HCCL_ERROR("RunAicpuRpcSrvLaunchV2 exist errors before, cqeStatus:%d, pollStatus:%d, group[%s], sqeType[%u]",
                   dfxInfo->cqeStatus, dfxInfo->pollStatus, commParam->hcomId, dfxInfo->cqeException.sqeType);
        if (dfxInfo->cqeException.sqeType == RT_STARS_SQE_TYPE_SDMA) {
            return TS_ERROR_AICPU_SDMA;
        }
        return HCCL_E_INTERNAL;
    }
    SetWorkflowMode(static_cast<HcclWorkflowMode>(tilingData->workflowMode));
    HCCL_DEBUG("[NsRecovery]check the suspending status in hcclCommAicpu");
    HcclComSuspendingFlag kfcFlag = HcclComSuspendingFlag ::isResume;
    CHK_RET(hcclCommAicpu->GetSuspendingFlag(kfcFlag));
    if (kfcFlag == HcclComSuspendingFlag::isSuspending) {
        HCCL_WARNING("[NsRecovery] the op should not be launched in hcclCommAicpu on the suspending status");
        AicpuHcclProcess::AicpuReleaseCommbyGroup(group);
        return 0;
    }
    hcclCommAicpu->SetNsStopLaunchStatus(false);
    HcclResult res = AicpuHcclProcess::AicpuRunRpcServerV2(hcclCommAicpu, tilingData, commParam);
    AicpuHcclProcess::AicpuReleaseCommbyGroup(group);
    if (res != HCCL_SUCCESS) {
        if (res == HCCL_E_OPRETRY_FAIL) {
            HCCL_RUN_INFO("Retry failed, support step retry");
            return TS_ERROR_RETRY_CONSTRAINT;
        } else if (res != HCCL_E_SUSPENDING) {
            if (dfxInfo->cqeException.sqeType == RT_STARS_SQE_TYPE_SDMA) {
                HCCL_ERROR("run AicpuRunRpcServerV2 failed. ret[%u]", TS_ERROR_AICPU_SDMA);
                return TS_ERROR_AICPU_SDMA;
            }
            HCCL_ERROR("run AicpuRunRpcServerV2 failed. ret[%d]", res);
            return res;
        } else {
            HCCL_INFO("aicpu is suspended");
            return AICPUSUSPENDING_ERROR;
        }
    }
    HCCL_INFO("end RunAicpuRpcSrvLaunchV2");
    return 0;
}

__attribute__((visibility("default"))) uint32_t RunAicpuTileXrInit(void *args) {
    HCCL_INFO("[TileXR][%s] enter", __func__);

    if (!args) {
        HCCL_ERROR("[TileXR][%s] args is null", __func__);
        return HCCL_E_PARA;
    }

    KFCResInitTask *ctxArgs = reinterpret_cast<KFCResInitTask *>(args);
    if (!ctxArgs->context) {
        HCCL_ERROR("[TileXR][%s] args context is null", __func__);
        return HCCL_E_PARA;
    }

    TileXrContext *tileCtx = reinterpret_cast<TileXrContext *>(ctxArgs->context);
    TileXrStreamInfo &streamInfo = tileCtx->streamInfo;
    u32 streamNum = streamInfo.streamNum;

    uint32_t devId = 0;
    CHK_RET(hrtDrvGetLocalDevIDByHostDevID(tileCtx->devId, &devId));

    HCCL_INFO("[TileXR][%s] collect stream SQ info begin, streamNum[%u]", __func__, streamNum);

    for (u32 i = 0; i < streamNum; i++) {
        streamInfo.statusList[i] = 0;
        streamInfo.sqBaseList[i] = 0;
        streamInfo.taskIdList[i] = 0;
        CHK_RET(QuerySqStatusByType(devId, streamInfo.sqidList[i], DRV_SQCQ_PROP_SQ_HEAD,
            streamInfo.headList[i]));
        CHK_RET(QuerySqStatusByType(devId, streamInfo.sqidList[i], DRV_SQCQ_PROP_SQ_TAIL,
            streamInfo.tailList[i]));
        CHK_RET(QuerySqStatusByType(devId, streamInfo.sqidList[i], DRV_SQCQ_PROP_SQ_DEPTH,
            streamInfo.depthList[i]));
        u64 sqAddr = 0;
        CHK_RET(QuerySqBaseAddr(devId, streamInfo.sqidList[i], sqAddr));
        streamInfo.sqBaseList[i] = sqAddr;
        u64 sqRegAddr = 0;
        CHK_RET(QuerySqAddrByType(devId, streamInfo.sqidList[i], DRV_SQCQ_PROP_SQ_REG_BASE, sqRegAddr));
        streamInfo.sqRegBaseList[i] = sqRegAddr;
    }

    HCCL_INFO("[TileXR][%s] collect stream SQ info end", __func__);

    return HCCL_SUCCESS;
}

__attribute__((visibility("default"))) uint32_t RunAicpuTileXrDaemon(void *args) {
    HCCL_INFO("[TileXR][%s] enter", __func__);

    if (!args) {
        HCCL_ERROR("[TileXR][%s] args is null", __func__);
        return HCCL_E_PARA;
    }

    KFCResInitTask *ctxArgs = reinterpret_cast<KFCResInitTask *>(args);
    if (!ctxArgs->context) {
        HCCL_ERROR("[TileXR][%s] args context is null", __func__);
        return HCCL_E_PARA;
    }

    TileXrContext *tileCtx = reinterpret_cast<TileXrContext *>(ctxArgs->context);
    TileXrStreamInfo &streamInfo = tileCtx->streamInfo;

    uint32_t devId = 0;
    CHK_RET(hrtDrvGetLocalDevIDByHostDevID(tileCtx->devId, &devId));

    HCCL_INFO("[TileXR][%s] daemon begin", __func__);

    uint32_t oldTailList[TILEXR_AIV_STREAM_USE_NUM] = {0};
    uint32_t *sqidList = reinterpret_cast<uint32_t *>(streamInfo.sqidList);
    uint32_t *headList = reinterpret_cast<uint32_t *>(streamInfo.headList);
    uint32_t *tailList = reinterpret_cast<uint32_t *>(streamInfo.tailList);
    uint32_t *depthList = reinterpret_cast<uint32_t *>(streamInfo.depthList);
    uint32_t *statusList = reinterpret_cast<uint32_t *>(streamInfo.statusList);
    uint64_t *sqBaseList = reinterpret_cast<uint64_t *>(streamInfo.sqBaseList);

    for (uint32_t i = 0; i < TILEXR_AIV_STREAM_USE_NUM; i++) {
        CHK_RET(QuerySqStatusByType(devId, sqidList[i], DRV_SQCQ_PROP_SQ_HEAD, headList[i]));
        CHK_RET(QuerySqStatusByType(devId, sqidList[i], DRV_SQCQ_PROP_SQ_TAIL, tailList[i]));
        CHK_RET(QuerySqStatusByType(devId, sqidList[i], DRV_SQCQ_PROP_SQ_DEPTH, depthList[i]));

        oldTailList[i] = tailList[i];
    }
    uint32_t localDepth = depthList[0];
    uint32_t exitSignalNum = 0;

    while (true) {
        for (uint32_t i = 0; i < TILEXR_AIV_STREAM_USE_NUM; i++) {
            uint32_t newTail = tailList[i];

            if (oldTailList[i] == newTail) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                continue;
            }

            HCCL_DEBUG("[TileXR][%s] detect new tail. devId[%u] i[%d] newTail[%u] oldTail[%u]",
                __func__, devId, i, newTail, oldTailList[i]);

            TileXrStarsMemcpyAsyncSqe* sqeCur = reinterpret_cast<TileXrStarsMemcpyAsyncSqe*>(sqBaseList[i]) + oldTailList[i];
            HCCL_DEBUG("[TileXR][%s] detect new sqe. devId[%u] i[%d] sqeCur[%p] length[%u] type[%u]",
                __func__, devId, i, sqeCur, sqeCur->length, sqeCur->header.type);

            uint32_t *srcAddr = (uint32_t *)*(uint64_t*)(&sqeCur->src_addr_low);
            uint32_t *dstAddr = (uint32_t *)*(uint64_t*)(&sqeCur->dst_addr_low);

            HCCL_DEBUG("[TileXR][%s] detect new sqe mem value before. devId[%u] i[%d] sqeCur[%p] "
                "length[%u] type[%u] srcValue[%u] dstValue[%u]",
                __func__, devId, i, sqeCur, sqeCur->length, sqeCur->header.type, *srcAddr, *dstAddr);

            // config Sq DB with newTail
            CHK_RET(ConfigSqStatusByType(devId, sqidList[i], DRV_SQCQ_PROP_SQ_TAIL, newTail));

            int sqeCnt = (newTail + localDepth - oldTailList[i]) % localDepth;
            (void)sqeCnt;

            oldTailList[i] = newTail;

            HCCL_INFO("[TileXR][%s] detect new sqe mem value after. devId[%u] i[%d] sqeCur[%p] "
                "length[%u] type[%u] srcValue[%u] dstValue[%u]",
                __func__, devId, i, sqeCur, sqeCur->length, sqeCur->header.type, *srcAddr, *dstAddr);
        }

        for (uint32_t i = 0; i < TILEXR_AIV_STREAM_USE_NUM; i++) {
            CHK_RET(QuerySqStatusByType(devId, sqidList[i], DRV_SQCQ_PROP_SQ_HEAD, headList[i]));
        }

        exitSignalNum = 0;
        for (uint32_t i = 0; i < TILEXR_AIV_STREAM_USE_NUM; i++) {
            // 收到退出信号 && 没有未处理 sqes
            uint32_t status = statusList[i];
            if (status == 1U && (oldTailList[i] == tailList[i])) {
                HCCL_INFO("[TileXR][%s] stream[%u] received exit && no sqes left. tail[%u] == oldTail[%u]",
                    __func__, i, tailList[i], oldTailList[i]);
                exitSignalNum++;
            } else {
                break;
            }
        }
        // 所有 stream 都退出
        if (exitSignalNum == TILEXR_AIV_STREAM_USE_NUM) {
            HCCL_INFO("[TileXR][%s] all streams received exit", __func__);
            break;
        }

        std::this_thread::sleep_for(std::chrono::microseconds(1));
    }

    HCCL_INFO("[TileXR][%s] daemon end", __func__);

    // reset status
    for (uint32_t i = 0; i < TILEXR_AIV_STREAM_USE_NUM; i++) {
        statusList[i] = 0;
    }

    return HCCL_SUCCESS;
}

__attribute__((visibility("default"))) uint32_t RunAicpuTileXrStopDaemon(void *args) {
    HCCL_INFO("[TileXR][%s] enter", __func__);

    if (!args) {
        HCCL_ERROR("[TileXR][%s] args is null.");
        return HCCL_E_PARA;
    }

    KFCResInitTask *ctxArgs = reinterpret_cast<KFCResInitTask *>(args);
    if (!ctxArgs->context) {
        HCCL_ERROR("[TileXR][%s] args context is null.");
        return HCCL_E_PARA;
    }

    TileXrContext *tileCtx = reinterpret_cast<TileXrContext *>(ctxArgs->context);
    TileXrStreamInfo &streamInfo = tileCtx->streamInfo;
    uint32_t *statusList = reinterpret_cast<uint32_t *>(streamInfo.statusList);
    // aicpu退出
    for (uint32_t i = 0; i < TILEXR_AIV_STREAM_USE_NUM; i++) {
        statusList[i] = 1;
    }
    HCCL_INFO("[TileXR][%s] end", __func__);
    return HCCL_SUCCESS;
}

}  // extern "C"
