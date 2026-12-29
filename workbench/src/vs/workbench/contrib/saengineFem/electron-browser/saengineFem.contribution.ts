/*---------------------------------------------------------------------------------------------
 *  Copyright (c) SAEngine contributors. All rights reserved.
 *  Licensed under the AGPL-3.0-only license. See LICENSE in the repository root for license information.
 *--------------------------------------------------------------------------------------------*/

import { IntervalTimer } from '../../../../base/common/async.js';
import { CancellationToken } from '../../../../base/common/cancellation.js';
import { Codicon } from '../../../../base/common/codicons.js';
import { URI } from '../../../../base/common/uri.js';
import { localize, localize2 } from '../../../../nls.js';
import { Action2, registerAction2 } from '../../../../platform/actions/common/actions.js';
import { CommandsRegistry } from '../../../../platform/commands/common/commands.js';
import { IFemDeriveRequest, IFemSolverService } from '../../../../platform/saengine/common/femSolver.js';
import { IConfigurationService } from '../../../../platform/configuration/common/configuration.js';
import { Extensions as ConfigurationExtensions, ConfigurationScope, IConfigurationRegistry } from '../../../../platform/configuration/common/configurationRegistry.js';
import { IInstantiationService, ServicesAccessor } from '../../../../platform/instantiation/common/instantiation.js';
import { INotificationService } from '../../../../platform/notification/common/notification.js';
import { Registry } from '../../../../platform/registry/common/platform.js';
import { EditorResourceAccessor } from '../../../common/editor.js';
import { IEditorService } from '../../../services/editor/common/editorService.js';
import { Extensions as OutputExtensions, IOutputChannelRegistry } from '../../../services/output/common/output.js';
import { resultsFolder } from '../browser/femResultsBar.js';
import { CFD_CANCEL_COMMAND, CFD_DETECT_COMMAND, CFD_OPENFOAM_SETTING, CFD_RESULTS_COMMAND, CFD_START_COMMAND, CFD_STATUS_COMMAND, CFD_WRITE_COMMAND, CFD_WSL_SETTING } from '../browser/femCfdWind.js';
import { FemModelEditorInput } from '../browser/femModelEditorInput.js';
import { resolvePython } from '../../saengineProject/electron-browser/pythonRuntime.js';
import { FEM_OUTPUT_CHANNEL_ID, FemAnalysisRunner } from './femAnalysisRunner.js';
import { problemsOrResult } from '../../saengineProject/electron-browser/engineRequests.js';

const category = localize2('saengine.category', "SAEngine");

Registry.as<IConfigurationRegistry>(ConfigurationExtensions.Configuration).registerConfiguration({
	id: 'saengine',
	title: localize('saengine.configurationTitle', "SAEngine"),
	type: 'object',
	properties: {
		// Alpha 9 L3: the user's own OpenFOAM, which SAEngine runs: only from this machine's settings.
		[CFD_OPENFOAM_SETTING]: {
			type: 'string',
			default: '',
			scope: ConfigurationScope.MACHINE,
			restricted: true,
			markdownDescription: localize('saengine.cfdWind.openfoam', "The OpenFOAM the **CFD Wind Tunnel** runs: its `etc/bashrc` or its installation folder, as a Linux path (inside WSL on Windows, for example `/usr/lib/openfoam/openfoam2412/etc/bashrc`). When empty, OpenFOAM is looked for on the login shell's PATH and in the usual install places. OpenFOAM is not part of SAEngine: SAEngine neither installs nor downloads it."),
		},
		[CFD_WSL_SETTING]: {
			type: 'string',
			default: '',
			scope: ConfigurationScope.MACHINE,
			restricted: true,
			markdownDescription: localize('saengine.cfdWind.wslDistribution', "Windows: the WSL distribution OpenFOAM is installed in (as `wsl -l` lists it, for example `Ubuntu-24.04`). When empty, WSL's default distribution."),
		},
	},
});

Registry.as<IOutputChannelRegistry>(OutputExtensions.OutputChannels).registerChannel({
	id: FEM_OUTPUT_CHANNEL_ID,
	label: localize('femAnalysisOutput', "SAEngine Analysis"),
	log: false,
});

registerAction2(class extends Action2 {
	constructor() {
		super({
			id: 'saengine.fem.runAnalysis',
			title: localize2('femRunAnalysis', "Run Analysis"),
			category,
			icon: Codicon.play,
			f1: true,
		});
	}

	override async run(accessor: ServicesAccessor, resource?: URI): Promise<void> {
		const editorService = accessor.get(IEditorService);
		const notificationService = accessor.get(INotificationService);
		const runner = accessor.get(IInstantiationService).createInstance(FemAnalysisRunner);

		const model = URI.isUri(resource) ? resource : EditorResourceAccessor.getOriginalUri(editorService.activeEditor);
		if (!model || !model.path.toLowerCase().endsWith('.osmodel')) {
			notificationService.info(localize('femRunAnalysis.noModel', "Open an .osmodel file to run its analysis."));
			return;
		}
		const outcome = await runner.run(model);
		if (outcome.status === 'done') {
			// The results open in the 3D view, not in the log (the log stays under Show Log).
			await editorService.openEditor(new FemModelEditorInput(model), { pinned: true });
		}
	}
});

/**
 * The analysis model derived from the building model and the project settings (`model.osmodel`
 * text). Internal: the FEM model editor calls it by id.
 */
CommandsRegistry.registerCommand('saengine.fem.derive', async (accessor, request: IFemDeriveRequest) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).deriveFem(python, request);
});

/**
 * The results of the model's last run that can be shown in 3D, and one result ready to draw.
 * Internal: the FEM model editor's results bar calls them by id.
 */
CommandsRegistry.registerCommand('saengine.fem.resultList', async (accessor, model: URI) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).getResultList(python, resultsFolder(model).fsPath, model.fsPath);
});

CommandsRegistry.registerCommand('saengine.fem.resultView', async (accessor, model: URI, key: string, mode?: number) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).getResultView(python, resultsFolder(model).fsPath, model.fsPath, key, mode);
});

/** The RC member design checks of the model's last run. Internal: the results bar calls it by id. */
CommandsRegistry.registerCommand('saengine.fem.design', async (accessor, model: URI) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).getDesignReport(python, resultsFolder(model).fsPath, model.fsPath);
});

/**
 * Fixed base against soil springs: derives and runs the fixed-base model beside the soil-spring
 * model (`08 FEM/model-fixed.osmodel`, whose run the foundation design reads) and compares them.
 * Internal: the FEM results bar and Run All call it by id.
 */
CommandsRegistry.registerCommand('saengine.fem.ssiCompare', async (accessor, args: { readonly projectRoot: string }) => {
	const python = resolvePython(accessor);
	return problemsOrResult(await accessor.get(IFemSolverService).ssiCompare(python, args.projectRoot), ['periods']);
});

/**
 * The mesh convergence check (`saengine.fem.mesh_check`): the beams' gravity end moments on the
 * project's mesh and on one twice as coarse. Internal: Run All calls it by id.
 */
CommandsRegistry.registerCommand('saengine.fem.meshCheck', async (accessor, args: { readonly projectRoot: string }) => {
	const python = resolvePython(accessor);
	return problemsOrResult(await accessor.get(IFemSolverService).meshCheck(python, args.projectRoot), ['maxChangePercent', 'skipped']);
});

/**
 * Design mode (`saengine.design`): the steel every element requires, the bars SAEngine
 * proposes per object type and foundation, and the part files with a proposal applied.
 * Internal: the Properties panel, the Design Reinforcement page and Run All call them by id
 * (femDesign.ts). The first two design every member again (up to a minute or two): the backend
 * runs them in worker threads, and keeps the required steel beside the results while the
 * project does not change.
 */
interface IDesignCommandArgs {
	readonly outDir: string;
	readonly projectPath: string;
	readonly mode?: 'byType' | 'splitTypes';
	readonly diameters?: readonly number[];
	readonly maxSizes?: number;
}

CommandsRegistry.registerCommand('saengine.design.required', async (accessor, args: IDesignCommandArgs) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'design/required', { outDir: args.outDir, projectPath: args.projectPath });
});

/**
 * Strut-and-tie models of D-regions (Strut-and-Tie Models, femStrutAndTieEditor.ts): one model
 * solved and checked with the project's code pack, and a model to start from. Internal: called by id.
 */
CommandsRegistry.registerCommand('saengine.design.strutAndTie', async (accessor, args: { readonly model: object; readonly projectPath?: string }) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'design/strutAndTie', { model: args.model, projectPath: args.projectPath });
});

CommandsRegistry.registerCommand('saengine.design.strutAndTieTemplate', async (accessor, args: { readonly template: string; readonly parameters?: object }) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'design/strutAndTieTemplate', { template: args.template, parameters: args.parameters });
});

/**
 * Alpha 9 L3, the CFD wind tunnel (CFD Wind Tunnel, femCfdWind.ts): finding the user's OpenFOAM
 * (this computer's settings name its location and WSL distribution), writing the cases, the
 * background run (started only by the page's Run), its status and cancel, and the results.
 * Internal: called by id with `{projectRoot, installation?}`.
 */
interface ICfdCommandArgs {
	readonly projectRoot?: string;
	readonly installation?: object;
}

function cfdMachine(accessor: ServicesAccessor): { openfoam: string; distribution: string } {
	const configuration = accessor.get(IConfigurationService);
	return {
		openfoam: configuration.getValue<string>(CFD_OPENFOAM_SETTING)?.trim() ?? '',
		distribution: configuration.getValue<string>(CFD_WSL_SETTING)?.trim() ?? '',
	};
}

function cfdEngine(accessor: ServicesAccessor, method: 'cfd/detect' | 'cfd/write' | 'cfd/start' | 'cfd/status' | 'cfd/cancel' | 'cfd/results', params: object): Promise<unknown> {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, method, params);
}

CommandsRegistry.registerCommand(CFD_DETECT_COMMAND, (accessor) => cfdEngine(accessor, 'cfd/detect', cfdMachine(accessor)));
CommandsRegistry.registerCommand(CFD_WRITE_COMMAND, (accessor, args: ICfdCommandArgs) => cfdEngine(accessor, 'cfd/write', { projectRoot: args?.projectRoot, installation: args?.installation }));
CommandsRegistry.registerCommand(CFD_START_COMMAND, (accessor, args: ICfdCommandArgs) => cfdEngine(accessor, 'cfd/start', { projectRoot: args?.projectRoot, ...cfdMachine(accessor) }));
CommandsRegistry.registerCommand(CFD_STATUS_COMMAND, (accessor, args: ICfdCommandArgs) => cfdEngine(accessor, 'cfd/status', { projectRoot: args?.projectRoot }));
CommandsRegistry.registerCommand(CFD_CANCEL_COMMAND, (accessor, args: ICfdCommandArgs) => cfdEngine(accessor, 'cfd/cancel', { projectRoot: args?.projectRoot }));
CommandsRegistry.registerCommand(CFD_RESULTS_COMMAND, (accessor, args: ICfdCommandArgs) => cfdEngine(accessor, 'cfd/results', { projectRoot: args?.projectRoot }));

/**
 * The earthquake design from the response spectrum of a run (scaling to 85 % of the static base
 * shear, orthogonal rule, accidental torsion, drifts; null when the project designs from the
 * static cases) and what the P-Delta analysis changed. Internal: the results bar calls them by
 * id (femSeismicDesign.ts) before the design checks.
 */
CommandsRegistry.registerCommand('saengine.fem.seismicDesign', async (accessor, args: IDesignCommandArgs) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/seismicDesign', { outDir: args.outDir, projectPath: args.projectPath });
});

CommandsRegistry.registerCommand('saengine.fem.secondOrder', async (accessor, args: IDesignCommandArgs) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/secondOrder', { outDir: args.outDir, projectPath: args.projectPath });
});

/**
 * The FEM results' charts, member detail window and Excel export (femResultsView.ts): the storey
 * response of a run, a member's forces along it, the columns' interaction diagrams (worked out
 * once per run by the design checks, minutes the first time) and tables written to `.xlsx`.
 * Internal: called by id.
 */
CommandsRegistry.registerCommand('saengine.fem.storyResponse', async (accessor, model: URI) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/storyResponse', { outDir: resultsFolder(model).fsPath, projectPath: model.fsPath });
});

/** Alpha 9 P4: the assessment of an existing building of a run (femResultsView.ts). Internal. */
CommandsRegistry.registerCommand('saengine.fem.existingAssessment', async (accessor, model: URI) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/existingAssessment', { outDir: resultsFolder(model).fsPath, projectPath: model.fsPath });
});

/** Alpha 9 L4: the nonlinear stability analysis (GMNIA, cables) of a run, kept or made anew (`run`). Internal. */
CommandsRegistry.registerCommand('saengine.fem.nonlinearStability', async (accessor, model: URI, run?: boolean) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/nonlinearStability', { outDir: resultsFolder(model).fsPath, projectPath: model.fsPath, run: !!run });
});

/** Alpha 9 L9: the bridges and special structures of Project Settings, kept beside the analysis model or computed anew (`run`). Internal. */
CommandsRegistry.registerCommand('saengine.fem.specialStructures', async (accessor, model: URI, run?: boolean) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'special/structures', { projectPath: model.fsPath, run: !!run });
});

/** Alpha 9 L6: the finite element (CBFEM) check of a steel member's end connection. Internal. */
CommandsRegistry.registerCommand('saengine.fem.connectionFe', async (accessor, model: URI, member?: string) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'design/connectionFe', { outDir: resultsFolder(model).fsPath, projectPath: model.fsPath, member });
});

/** Automatic PT tendon layout proposal and application, plus PT time-step loss settings. Internal. */
CommandsRegistry.registerCommand('saengine.fem.ptProposeLayout', async (accessor, args: {
	readonly projectPath: string;
	readonly slabId: string;
	readonly balancedShare?: number;
	readonly targetPrecompression?: number;
	readonly cover?: number;
	readonly bandedDirection?: string;
}) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'design/ptProposeLayout', args);
});

CommandsRegistry.registerCommand('saengine.fem.ptApplyLayout', async (accessor, args: {
	readonly projectPath: string;
	readonly slabId: string;
	readonly tendons: readonly object[];
	readonly replaceExisting?: boolean;
}) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'design/ptApplyLayout', args);
});

CommandsRegistry.registerCommand('saengine.fem.ptUpdateSettings', async (accessor, args: {
	readonly projectPath: string;
	readonly lossMethod?: 'lump' | 'timeStep';
	readonly relativeHumidity?: number;
	readonly volumeSurfaceRatio?: number;
	readonly relaxationClass?: 'low' | 'normal';
}) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'design/ptUpdateSettings', args);
});

CommandsRegistry.registerCommand('saengine.fem.memberForces',async (accessor, model: URI, member: string) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/memberForces', { outDir: resultsFolder(model).fsPath, projectPath: model.fsPath, member });
});

CommandsRegistry.registerCommand('saengine.fem.columnInteraction', async (accessor, model: URI, member?: string) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/columnInteraction', { outDir: resultsFolder(model).fsPath, projectPath: model.fsPath, member });
});

CommandsRegistry.registerCommand('saengine.fem.exportXlsx', async (accessor, target: URI, sheets: readonly object[]) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/exportXlsx', { path: target.fsPath, sheets });
});

/**
 * The result tables, one at a time (femModelEditor.ts): the index of a run's results and their
 * tables (`saengine.fem.tableIndex`), one table of one result (`saengine.fem.table`), and the
 * chosen tables streamed to a workbook (`saengine.fem.exportTables`; its progress reported
 * every second, stopped when its token is cancelled). Internal: called by id.
 */
CommandsRegistry.registerCommand('saengine.fem.tableIndex', async (accessor, model: URI) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/tableIndex', { outDir: resultsFolder(model).fsPath, projectPath: model.fsPath });
});

CommandsRegistry.registerCommand('saengine.fem.table', async (accessor, model: URI, key: string, table: string) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'fem/table', { outDir: resultsFolder(model).fsPath, projectPath: model.fsPath, key, table });
});

interface IFemExportTablesArgs {
	readonly keys?: readonly string[];
	readonly tables?: readonly string[];
	readonly extra?: readonly object[];
	/** Told the table being written: (done, total, what). */
	readonly onProgress?: (done: number, total: number, message: string) => void;
}

interface IFemExportProgress {
	readonly running?: boolean;
	readonly done?: number;
	readonly total?: number;
	readonly message?: string;
}

CommandsRegistry.registerCommand('saengine.fem.exportTables', async (accessor, model: URI, target: URI, args: IFemExportTablesArgs, token?: CancellationToken) => {
	const python = resolvePython(accessor);
	const solver = accessor.get(IFemSolverService);
	const cancel = token?.onCancellationRequested(() => {
		solver.engine(python, 'fem/exportCancel', {}).catch(() => { /* the export ends anyway */ });
	});
	const poll = new IntervalTimer();
	poll.cancelAndSet(() => {
		solver.engine(python, 'fem/exportProgress', {}).then(raw => {
			const state = raw as IFemExportProgress | undefined;
			if (state?.running && typeof state.done === 'number' && typeof state.total === 'number') {
				args.onProgress?.(state.done, state.total, state.message ?? '');
			}
		}, () => { /* the export's own answer reports failures */ });
	}, 1000);
	try {
		return await solver.engine(python, 'fem/exportTables', {
			outDir: resultsFolder(model).fsPath,
			projectPath: model.fsPath,
			path: target.fsPath,
			...(args.keys ? { keys: args.keys } : {}),
			...(args.tables ? { tables: args.tables } : {}),
			...(args.extra ? { extra: args.extra } : {}),
		});
	} finally {
		poll.dispose();
		cancel?.dispose();
	}
});

CommandsRegistry.registerCommand('saengine.design.proposal', async (accessor, args: IDesignCommandArgs) => {
	const python = resolvePython(accessor);
	const options = {
		mode: args.mode ?? 'byType',
		...(args.diameters ? { diameters: args.diameters } : {}),
		...(args.maxSizes !== undefined ? { maxSizes: args.maxSizes } : {}),
	};
	return accessor.get(IFemSolverService).engine(python, 'design/proposal', { outDir: args.outDir, projectPath: args.projectPath, options });
});

// Stop Waiting on Design Reinforcement: the engine stops the proposals at their next check
// (`saengine/cancelJobs`, R1-1 of re-walk 1); nothing to stop when the engine is not running.
CommandsRegistry.registerCommand('saengine.design.cancelProposal', async accessor => {
	const python = resolvePython(accessor);
	const answer = await accessor.get(IFemSolverService).engine(python, 'saengine/cancelJobs', { methods: ['design/proposal'] }) as { cancelled?: number } | undefined;
	return answer?.cancelled ?? 0;
});

CommandsRegistry.registerCommand('saengine.design.apply', async (accessor, args: { readonly objectsText: string; readonly bimText?: string | null; readonly floorPlanText?: string; readonly substructureText?: string; readonly proposal: object }) => {
	const python = resolvePython(accessor);
	return accessor.get(IFemSolverService).engine(python, 'design/applyProposal', {
		objectsText: args.objectsText,
		// A project without a building model: the backend applies to an empty one.
		bimText: args.bimText ?? null,
		floorPlanText: args.floorPlanText,
		substructureText: args.substructureText,
		proposal: args.proposal,
	});
});

// R3-3: whether Run All would run the analysis again with these files (the stamp it keeps the
// results by), for the Apply banner; null when the backend cannot tell.
CommandsRegistry.registerCommand('saengine.design.analysisChanged', async (accessor, args: { readonly projectRoot: string; readonly objectsText: string; readonly bimText?: string }) => {
	const python = resolvePython(accessor);
	const answer = await accessor.get(IFemSolverService).engine(python, 'design/analysisChanged', { projectRoot: args.projectRoot, objectsText: args.objectsText, ...(args.bimText !== undefined ? { bimText: args.bimText } : {}) }) as { changed?: unknown } | undefined;
	return typeof answer?.changed === 'boolean' ? answer.changed : null;
});
