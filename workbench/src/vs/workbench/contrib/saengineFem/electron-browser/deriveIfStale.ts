/*---------------------------------------------------------------------------------------------
 *  Copyright (c) SAEngine contributors. All rights reserved.
 *  Licensed under the AGPL-3.0-only license. See LICENSE in the repository root for license information.
 *--------------------------------------------------------------------------------------------*/

import { joinPath } from '../../../../base/common/resources.js';
import { URI } from '../../../../base/common/uri.js';
import { ICommandService } from '../../../../platform/commands/common/commands.js';
import { IFileService } from '../../../../platform/files/common/files.js';
import { ServicesAccessor } from '../../../../platform/instantiation/common/instantiation.js';
import { ISaengineProjectService, partById } from '../../../services/saengineProject/common/saengineProject.js';
import { ITextFileService } from '../../../services/textfile/common/textfiles.js';
import { ARCHITECTURE_DERIVATION_SOURCE, DERIVATION_INPUTS, deriveAnalysisModel, derivationState, LOADS_DERIVATION_SOURCE, partFile } from '../browser/femDerivationBar.js';
import { errorSummary } from '../browser/femResultsBar.js';

export interface IDerivedIfStale {
	readonly ok: boolean;
	readonly derived: boolean;
	readonly message?: string;
}

/**
 * Derives the project's analysis model again when it is not derived yet or its sources changed;
 * any other model is left as it is. Edited part files are saved first: the engine reads them from
 * disk (the soil report too: the derivation takes the site class from the saved file).
 */
export async function deriveIfStale(accessor: ServicesAccessor, model: URI): Promise<IDerivedIfStale> {
	const project = accessor.get(ISaengineProjectService).project;
	const commandService = accessor.get(ICommandService);
	const fileService = accessor.get(IFileService);
	const textFileService = accessor.get(ITextFileService);
	if (!project || partFile(project.root, 'fem').toString() !== model.toString()) {
		return { ok: true, derived: false }; // not the project's derived model
	}
	const readText = (resource: URI) => fileService.readFile(resource).then(content => content.value.toString(), () => undefined);
	try {
		for (const id of new Set(['floorPlan', 'structure', ...DERIVATION_INPUTS, 'substructure', 'soil', 'mep'])) {
			const part = partById(id);
			const file = part?.mainFile && joinPath(project.root, part.folder, part.mainFile);
			if (file && textFileService.isDirty(file)) {
				await textFileService.save(file);
			}
		}
		const texts = new Map<string, string | undefined>();
		for (const id of DERIVATION_INPUTS) {
			const part = partById(id);
			if (part?.mainFile) {
				texts.set(id, await readText(joinPath(project.root, part.folder, part.mainFile)));
			} else if (id === LOADS_DERIVATION_SOURCE.part || id === ARCHITECTURE_DERIVATION_SOURCE.part) {
				texts.set(id, await readText(partFile(project.root, id)));
			} else {
				texts.set(id, undefined);
			}
		}
		let description: unknown;
		try {
			description = JSON.parse(await readText(model) ?? '')?.meta?.description;
		} catch {
			description = undefined; // no model yet
		}
		const state = derivationState(description, texts);
		if (state.derived && !state.changed.length) {
			return { ok: true, derived: false };
		}
		const outcome = await deriveAnalysisModel(commandService, fileService, project.root, texts);
		return { ok: outcome.ok, derived: outcome.ok, message: outcome.message };
	} catch (error) {
		return { ok: false, derived: false, message: errorSummary(error) };
	}
}
