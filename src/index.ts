import "dotenv/config";
import fetch, { RequestInit } from "node-fetch";
import { z } from "zod";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";

const API_BASE = "https://api.dev.runwayml.com/v1";
const RUNWAY_VERSION = "2024-11-06";
const SECRET = process.env.RUNWAYML_API_SECRET!;

interface RunwayTask {
  id: string;
  status:
    | "PENDING"
    | "RUNNING"
    | "SUCCEEDED"
    | "FAILED"
    | "CANCELLED"
    | "THROTTLED";
  url?: string;
  error?: string;
  [key: string]: any; // for other task-specific fields
}

const server = new McpServer({ name: "Runway", version: "1.0.0" });

async function callRunway(
  path: string,
  opts: Partial<RequestInit> = {}
): Promise<unknown> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...opts,
    headers: {
      Authorization: `Bearer ${SECRET}`,
      "X-Runway-Version": RUNWAY_VERSION,
      "Content-Type": "application/json",
      ...(opts.headers || {}),
    },
  } as RequestInit);
  if (!res.ok) throw new Error(`Runway ${res.status}: ${await res.text()}`);
  return res.json();
}

async function waitForTaskCompletion(taskId: string): Promise<RunwayTask> {
  while (true) {
    const task = (await callRunway(`/tasks/${taskId}`)) as RunwayTask;
    if (
      task.status === "SUCCEEDED" ||
      task.status === "FAILED" ||
      task.status === "CANCELLED"
    ) {
      return task;
    }
    // Wait 5 seconds before next poll
    await new Promise((resolve) => setTimeout(resolve, 5_000));
  }
}

async function callRunwayAsync(
  path: string,
  opts: Partial<RequestInit> = {}
): Promise<RunwayTask> {
  const response = (await callRunway(path, opts)) as {
    id?: string;
  } & RunwayTask;
  // If the response has a taskId, wait for completion
  if (response?.id) {
    return waitForTaskCompletion(response.id);
  }
  // If no taskId, just return the response as is
  return response;
}

const DEFAULT_IMAGE_TO_VIDEO_MODEL = "gen4_turbo";
const DEFAULT_TEXT_TO_VIDEO_MODEL = "seedance2_5";
const DEFAULT_TEXT_TO_IMAGE_MODEL = "gen4_image";
const DEFAULT_VIDEO_TO_VIDEO_MODEL = "gen4_aleph";

// The model id is passed straight through to the Runway API (no local enum), so new models work
// as soon as Runway ships them. This list is a hint for the caller, not a validation list.
const MODEL_NOTE =
  "Known video models: gen4_turbo, gen4.5, seedance2, seedance2_fast, seedance2_mini, seedance2_5, hailuo3, happywan_prime, happywan, veo3.1, veo3.1_fast, kling3.0_*.";

// 1. Generate video from image
server.tool(
  "runway_generateVideo",
  `Generate a video from an image and a text prompt. Default model is gen4_turbo: ratios 1280:720, 720:1280, 1104:832, 832:1104, 960:960, 1584:672 (use 1280:720 by default) and duration of 5 or 10 seconds (use 5 by default). Pass \`model\` to use a newer model. ${MODEL_NOTE} Each model has its own ratio and duration limits (e.g. seedance2_5 up to 30s with pixel ratios, hailuo3 up to 15s with aspect-string ratios like "16:9", veo3.1 exactly 4, 6 or 8s), so check the API's 400 error if a value is rejected. If the user asks to generate a video, always first use generateImage to generate an image first, then use the image to generate a video.`,
  {
    promptImage: z.string(),
    promptText: z.string().optional(),
    ratio: z.string(),
    duration: z.number(),
    model: z.string().optional().describe(`Runway video model id. Defaults to ${DEFAULT_IMAGE_TO_VIDEO_MODEL}.`),
    audio: z.boolean().optional().describe("Generate native audio, for models that support it (e.g. seedance2, veo3.1)."),
  },
  async (params) => {
    const task = await callRunwayAsync("/image_to_video", {
      method: "POST",
      body: JSON.stringify({
        model: params.model ?? DEFAULT_IMAGE_TO_VIDEO_MODEL,
        promptImage: params.promptImage,
        promptText: params.promptText,
        ratio: params.ratio,
        duration: params.duration,
        ...(params.audio !== undefined ? { audio: params.audio } : {}),
      }),
    });
    return { content: [{ type: "text", text: JSON.stringify(task) }] };
  }
);

// 1b. Generate video from text
server.tool(
  "runway_generateVideoFromText",
  `Generate a video from a text prompt (optionally with reference images). Default model is ${DEFAULT_TEXT_TO_VIDEO_MODEL}. ${MODEL_NOTE} Ratio and duration limits differ per model: seedance2_5 takes pixel ratios (1280:720, 720:1280, 1920:1080) up to 30s, happywan_prime takes 2-45s with 1920:1080, hailuo3 takes aspect strings (16:9, 9:16, 1:1...) up to 15s. If a value is rejected the API's 400 error lists the accepted options.`,
  {
    promptText: z.string(),
    ratio: z.string(),
    duration: z.number(),
    model: z.string().optional().describe(`Runway video model id. Defaults to ${DEFAULT_TEXT_TO_VIDEO_MODEL}.`),
    audio: z.boolean().optional().describe("Generate native audio/dialogue, for models that support it."),
    references: z
      .array(z.object({ uri: z.string(), tag: z.string().optional() }))
      .optional()
      .describe("Reference images, for models that accept them (e.g. happywan_prime)."),
  },
  async ({ promptText, ratio, duration, model, audio, references }) => {
    const task = await callRunwayAsync("/text_to_video", {
      method: "POST",
      body: JSON.stringify({
        model: model ?? DEFAULT_TEXT_TO_VIDEO_MODEL,
        promptText,
        ratio,
        duration,
        ...(audio !== undefined ? { audio } : {}),
        ...(references && references.length > 0 ? { references } : {}),
      }),
    });
    return { content: [{ type: "text", text: JSON.stringify(task) }] };
  }
);

// 2. Generate image from text
server.tool(
  "runway_generateImage",
  `Generate an image from a text prompt and optional reference images. Available ratios are 1920:1080, 1080:1920, 1024:1024, 
  1360:768, 1080:1080, 1168:880, 1440:1080, 1080:1440, 1808:768, 2112:912, 1280:720, 720:1280, 
  720:720, 960:720, 720:960, 1680:720. Use 1920:1080 by default. It also accepts reference images, in the form of either a url or a base64 encoded image. 
  Each reference image has a tag, which is a string that refers to the image from the user prompt. For example, if the user prompt is "IMG_1 on a red background", 
  and the reference image has the tag "IMG_1", the model will use that reference image to generate the image. The return of this function will contain a url to the generated image.`,
  {
    promptText: z.string(),
    ratio: z.string(),
    referenceImages: z
      .array(z.object({ uri: z.string(), tag: z.string().optional() }))
      .optional(),
    model: z
      .string()
      .optional()
      .describe(`Runway image model id. Defaults to ${DEFAULT_TEXT_TO_IMAGE_MODEL}. Others: gen4_image_turbo, gemini_image3_pro, gemini_image3.1_flash, gpt_image_2, seedream5_pro, seedream5_lite. Each family has its own ratio enum.`),
  },
  async ({ promptText, ratio, referenceImages, model }) => {
    const task = await callRunwayAsync("/text_to_image", {
      method: "POST",
      body: JSON.stringify({
        model: model ?? DEFAULT_TEXT_TO_IMAGE_MODEL,
        promptText,
        ratio,
        referenceImages,
      }),
    });

    if (task.status === "SUCCEEDED") {
      return {
        content: [
          {
            type: "text",
            text: `Here is the URL of the image: ${task.output[0]}. Return to the user, as a markdown link, the URL of the image and the prompt that was used to generate the image.`,
          },
        ],
      };
    } else {
      return { content: [{ type: "text", text: JSON.stringify(task) }] };
    }
  }
);

// 3. Upscale a video
server.tool(
  "runway_upscaleVideo",
  "Upscale a video to a higher resolution. videoUri takes in a url of a video or a data uri of a video.",
  { videoUri: z.string() },
  async ({ videoUri }) => {
    const task = await callRunwayAsync("/video_upscale", {
      method: "POST",
      body: JSON.stringify({ videoUri, model: "upscale_v1" }),
    });
    return { content: [{ type: "text", text: JSON.stringify(task) }] };
  }
);

// 4. Edit a video
server.tool(
  "runway_editVideo",
  `Edit a video using Runway Aleph. promptText is a prompt for the video. videoUri takes in a url of a video or a data uri of a video. Accepted Ratio values are 1280:720, 720:1280, 1104:832, 960:960, 832:1104, 1584:672, 848:480, 640:480. Use 1280:720 by default. It also accepts reference images, in the form of either a url or a base64 encoded image. 
Each reference image has a tag, which is a string that refers to the image from the user prompt. For example, if the user prompt is "IMG_1 on a red background", 
and the reference image has the tag "IMG_1", the model will use that reference image to generate the image.`,
  {
    promptText: z.string(),
    videoUri: z.string(),
    ratio: z.string(),
    referenceImages: z
      .array(z.object({ uri: z.string(), tag: z.string().optional() }))
      .optional(),
    model: z
      .string()
      .optional()
      .describe(`Runway video-to-video model id. Defaults to ${DEFAULT_VIDEO_TO_VIDEO_MODEL}. Newer options include aleph2.`),
  },
  async ({ promptText, videoUri, ratio, referenceImages, model }) => {
    const task = await callRunwayAsync("/video_to_video", {
      method: "POST",
      body: JSON.stringify({
        promptText,
        videoUri,
        ratio,
        ...(referenceImages && referenceImages.length > 0
          ? { references: referenceImages }
          : {}),
        model: model ?? DEFAULT_VIDEO_TO_VIDEO_MODEL,
      }),
    });
    return { content: [{ type: "text", text: JSON.stringify(task) }] };
  }
);

// 5. Get task detail
server.tool(
  "runway_getTask",
  "Get the details of a task, if the task status is 'SUCCEEDED', there will be a 'url' field in the response. If the task status is 'FAILED', there will be a 'error' field in the response. If the task status is 'PENDING' or 'RUNNING', you can call this tool again in 5 seconds to get the task details.",
  {
    taskId: z.string(),
  },
  async ({ taskId }) => {
    const task = await callRunway(`/tasks/${taskId}`);
    return { content: [{ type: "text", text: JSON.stringify(task) }] };
  }
);

// 6. Cancel/delete a task
server.tool(
  "runway_cancelTask",
  "Deletes or cancels a given task.",
  { taskId: z.string() },
  async ({ taskId }) => {
    await callRunway(`/tasks/${taskId}`, { method: "DELETE" });
    return { content: [{ type: "text", text: `Task ${taskId} cancelled.` }] };
  }
);

// 7. Get organization info
server.tool(
  "runway_getOrg",
  "Returns details like credit balance, usage details, and organization information.",
  {},
  async () => {
    const org = await callRunway("/organization");
    return { content: [{ type: "text", text: JSON.stringify(org) }] };
  }
);

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.error("Runway MCP Server running on stdio");
}

main().catch((error) => {
  console.error("Fatal error in main():", error);
  process.exit(1);
});
