import { badRequest } from '@/lib/api-error';
import { assertUserCanAccessModel } from '@/lib/db/userCanAccess';
import { getInferenceImageInputSupported } from '@/lib/utils/inference';
import { RequestOptionalUser, withOptionalUser } from '@/lib/with-user';
import { NextResponse } from 'next/server';

/** Whether the inference host serving `modelId` takes image prompts; the UI shows image controls on this. */
export const POST = withOptionalUser(async (request: RequestOptionalUser) => {
  const body = await request.json().catch(() => undefined);
  const modelId = body?.modelId;
  if (typeof modelId !== 'string' || modelId === '') {
    throw badRequest('Missing modelId.');
  }
  await assertUserCanAccessModel(modelId, request.user);
  const imageInput = await getInferenceImageInputSupported(modelId, request.user);
  return NextResponse.json({ imageInput });
});
