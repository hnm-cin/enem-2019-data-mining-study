"""Create a KNIME workflow that uses native KNIME nodes only.

This workflow does not call the project's Python scripts. It reads the
consolidated CSV, derives KPI helper columns with Rule Engine nodes, computes
KPI aggregation tables with GroupBy nodes, trains a KNIME Decision Tree, and
connects it to KNIME's native Decision Tree View.
"""

from __future__ import annotations

import html
import shutil
import zipfile
from pathlib import Path


WORKFLOW_NAME = "ENEM_2019_Data_Mining_KNIME"
ROOT = Path("knime_workflows")
WORKFLOW_DIR = ROOT / WORKFLOW_NAME
ARCHIVE_PATH = ROOT / f"{WORKFLOW_NAME}.knwf"
PROJECT_DIR = Path.cwd().resolve()
CSV_PATH = PROJECT_DIR / "enem_2019_filtrado_reduzido_final.csv"

FEATURE_COLUMNS = [
    "ATRASO_ESCOLAR",
    "STATUS_EDUCACIONAL",
    "ESCOLARIDADE_PAI_NIVEL",
    "ESCOLARIDADE_MAE_NIVEL",
    "OCUPACAO_PAI_NIVEL",
    "OCUPACAO_MAE_NIVEL",
    "PAIS_ESCOLARIDADE_MAX",
    "PAIS_OCUPACAO_MAX",
    "PAIS_INFO_DESCONHECIDA",
    "BENS_SCORE",
    "DESEQUILIBRIO_NOTAS_OBJETIVAS",
    "RENDA_FAMILIAR_PER_CAPITA",
    "MORADIA_ALTO_PADRAO",
    "ALTO_DESEMPENHO_LABEL",
]

LOGREG_FEATURE_COLUMNS = [
    "ATRASO_ESCOLAR",
    "STATUS_EDUCACIONAL",
    "PAIS_INFO_DESCONHECIDA",
    "BENS_SCORE",
    "RENDA_FAMILIAR_PER_CAPITA",
    "MORADIA_ALTO_PADRAO",
]

LOGREG_PREDICTION_COLUMN = "ALTO_DESEMPENHO_LABEL (prediction)"


def x(value: str) -> str:
    return html.escape(value, quote=True).replace("\n", "%%00010")


def node_ref(node_id: int, name: str, xpos: int, ypos: int, width: int = 120, height: int = 80) -> str:
    return f"""<config key="node_{node_id}">
<entry key="id" type="xint" value="{node_id}"/>
<entry key="node_settings_file" type="xstring" value="{x(name)} (#{node_id})/settings.xml"/>
<entry key="node_is_meta" type="xboolean" value="false"/>
<entry key="node_type" type="xstring" value="NativeNode"/>
<entry key="ui_classname" type="xstring" value="org.knime.core.node.workflow.NodeUIInformation"/>
<config key="ui_settings">
<config key="extrainfo.node.bounds">
<entry key="array-size" type="xint" value="4"/>
<entry key="0" type="xint" value="{xpos}"/>
<entry key="1" type="xint" value="{ypos}"/>
<entry key="2" type="xint" value="{width}"/>
<entry key="3" type="xint" value="{height}"/>
</config>
</config>
</config>
"""


def conn(idx: int, source: int, dest: int, source_port: int = 1, dest_port: int = 1) -> str:
    return f"""<config key="connection_{idx}">
<entry key="sourceID" type="xint" value="{source}"/>
<entry key="destID" type="xint" value="{dest}"/>
<entry key="sourcePort" type="xint" value="{source_port}"/>
<entry key="destPort" type="xint" value="{dest_port}"/>
</config>
"""


def workflow_xml() -> str:
    nodes = [
        (1, "CSV Reader", 60, 180, 110, 80),
        (2, "KPI Has Computer", 230, 180, 140, 80),
        (3, "KPI Has Internet", 420, 180, 140, 80),
        (4, "KPI Vulnerability Group", 610, 180, 160, 80),
        (5, "KPI Low Income Performance", 820, 180, 190, 80),
        (6, "Tree Target Label", 1050, 180, 150, 80),
        (7, "KPI Computer Means", 230, 340, 150, 80),
        (8, "KPI Internet Means", 420, 340, 150, 80),
        (9, "KPI Vulnerability Means", 610, 340, 170, 80),
        (10, "KPI Low Income Counts", 820, 340, 180, 80),
        (11, "Tree Columns", 1050, 340, 130, 80),
        (12, "Partitioning", 1240, 340, 130, 80),
        (13, "Decision Tree Learner", 1430, 300, 160, 90),
        (14, "Decision Tree View", 1630, 300, 150, 90),
        (15, "Logistic Regression Learner", 1240, 500, 180, 90),
        (16, "Logistic Regression Predictor", 1470, 500, 190, 90),
        (17, "Logistic Surrogate Columns", 1690, 500, 180, 90),
        (18, "Logistic Regression Tree Learner", 1910, 500, 210, 90),
        (19, "Logistic Regression Tree View", 2150, 500, 200, 90),
    ]
    connections = [
        conn(0, 1, 2),
        conn(1, 2, 3),
        conn(2, 3, 4),
        conn(3, 4, 5),
        conn(4, 5, 6),
        conn(5, 6, 7),
        conn(6, 6, 8),
        conn(7, 6, 9),
        conn(8, 6, 10),
        conn(9, 6, 11),
        conn(10, 11, 12),
        conn(11, 12, 13),
        conn(12, 13, 14),
        conn(13, 12, 15),
        conn(14, 15, 16, 1, 1),
        conn(15, 11, 16, 1, 2),
        conn(16, 16, 17),
        conn(17, 17, 18),
        conn(18, 18, 19),
    ]
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<config xmlns="http://www.knime.org/2008/09/XMLConfig" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.knime.org/2008/09/XMLConfig http://www.knime.org/XMLConfig_2008_09.xsd" key="workflow.knime">
<entry key="created_by" type="xstring" value="3.7.0.v201812041331"/>
<entry key="created_by_nightly" type="xboolean" value="false"/>
<entry key="version" type="xstring" value="3.7.0"/>
<entry key="name" type="xstring" value="{WORKFLOW_NAME}"/>
<config key="authorInformation">
<entry key="authored-by" type="xstring" value="Codex"/>
<entry key="authored-when" type="xstring" value="2026-05-12 00:00:00 -0300"/>
<entry key="lastEdited-by" type="xstring" value="Codex"/>
<entry key="lastEdited-when" type="xstring" value="2026-05-12 00:00:00 -0300"/>
</config>
<config key="nodeAnnotation">
<entry key="text" type="xstring" value="Workflow KNIME nativo: nenhum script Python e chamado. KPIs via Rule Engine + GroupBy; arvore navegavel via Decision Tree Learner + Decision Tree View."/>
<entry key="bgcolor" type="xint" value="16777164"/>
<entry key="x-coordinate" type="xint" value="40"/>
<entry key="y-coordinate" type="xint" value="70"/>
<entry key="width" type="xint" value="780"/>
<entry key="height" type="xint" value="50"/>
<entry key="alignment" type="xstring" value="LEFT"/>
<entry key="borderSize" type="xint" value="0"/>
<entry key="borderColor" type="xint" value="16777215"/>
<entry key="defFontSize" type="xint" value="12"/>
<entry key="annotation-version" type="xint" value="20151123"/>
<config key="styles"/>
</config>
<entry key="customDescription" type="xstring" value="Workflow nativo KNIME para KPIs de negocio e arvore navegavel do ENEM 2019 a partir do CSV consolidado."/>
<entry key="state" type="xstring" value="IDLE"/>
<config key="workflow_credentials"/>
<config key="nodes">
{''.join(node_ref(*n) for n in nodes)}</config>
<config key="connections">
{''.join(connections)}</config>
<config key="workflow_editor_settings">
<entry key="workflow.editor.snapToGrid" type="xboolean" value="true"/>
<entry key="workflow.editor.ShowGrid" type="xboolean" value="true"/>
<entry key="workflow.editor.gridX" type="xint" value="20"/>
<entry key="workflow.editor.gridY" type="xint" value="20"/>
<entry key="workflow.editor.zoomLevel" type="xdouble" value="0.8"/>
<entry key="workflow.editor.curvedConnections" type="xboolean" value="true"/>
<entry key="workflow.editor.connectionWidth" type="xint" value="1"/>
</config>
</config>
"""


def base_node_settings(model: str, annotation: str, factory: str, node_name: str, bundle: str = "org.knime.base") -> str:
    if bundle == "org.knime.jsnippets":
        bundle_name = "KNIME Java Snippet Nodes"
        feature_name = "KNIME Javasnippet"
        feature_symbolic = "org.knime.features.javasnippet.feature.group"
        version = "5.11.0.v202602191748"
    elif bundle == "org.knime.ext.jep":
        bundle_name = "KNIME Math Expression Node"
        feature_name = "KNIME Math Expression (JEP)"
        feature_symbolic = "org.knime.features.ext.jep.feature.group"
        version = "5.11.0.v202602211511"
    elif bundle == "org.knime.base.views":
        bundle_name = "KNIME Views"
        feature_name = "KNIME Views"
        feature_symbolic = "org.knime.features.base.views.feature.group"
        version = "5.11.0.v202602211516"
    else:
        bundle_name = "KNIME Base Nodes"
        feature_name = "KNIME Base nodes"
        feature_symbolic = "org.knime.features.base.feature.group"
        version = "5.11.0.v202602201626"

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<config xmlns="http://www.knime.org/2008/09/XMLConfig" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.knime.org/2008/09/XMLConfig http://www.knime.org/XMLConfig_2008_09.xsd" key="settings.xml">
<entry key="node_file" type="xstring" value="settings.xml"/>
<config key="flow_stack"/>
<config key="internal_node_subsettings"><entry key="memory_policy" type="xstring" value="CacheSmallInMemory"/></config>
{model}
<config key="nodeAnnotation">
<entry key="text" type="xstring" value="{x(annotation)}"/>
<entry key="contentType" type="xstring" value="text/plain"/>
<entry key="bgcolor" type="xint" value="16777215"/>
<entry key="x-coordinate" type="xint" value="0"/>
<entry key="y-coordinate" type="xint" value="0"/>
<entry key="width" type="xint" value="180"/>
<entry key="height" type="xint" value="40"/>
<entry key="alignment" type="xstring" value="CENTER"/>
<entry key="borderSize" type="xint" value="0"/>
<entry key="borderColor" type="xint" value="0"/>
<entry key="defFontSize" type="xint" value="9"/>
<entry key="annotation-version" type="xint" value="20151123"/>
<config key="styles"/>
</config>
<entry key="customDescription" type="xstring" isnull="true" value=""/>
<entry key="state" type="xstring" value="CONFIGURED"/>
<entry key="factory" type="xstring" value="{factory}"/>
<entry key="node-name" type="xstring" value="{node_name}"/>
<entry key="node-bundle-name" type="xstring" value="{bundle_name}"/>
<entry key="node-bundle-symbolic-name" type="xstring" value="{bundle}"/>
<entry key="node-bundle-vendor" type="xstring" value="KNIME AG, Zurich, Switzerland"/>
<entry key="node-bundle-version" type="xstring" value="{version}"/>
<entry key="node-feature-name" type="xstring" value="{feature_name}"/>
<entry key="node-feature-symbolic-name" type="xstring" value="{feature_symbolic}"/>
<entry key="node-feature-vendor" type="xstring" value="KNIME AG, Zurich, Switzerland"/>
<entry key="node-feature-version" type="xstring" value="{version}"/>
<config key="factory_settings"/>
<entry key="name" type="xstring" value="{node_name}"/>
<entry key="hasContent" type="xboolean" value="false"/>
<entry key="isInactive" type="xboolean" value="false"/>
<config key="ports">
<config key="port_1"><entry key="index" type="xint" value="1"/><entry key="port_dir_location" type="xstring" isnull="true" value=""/></config>
</config>
<config key="filestores"><entry key="file_store_location" type="xstring" isnull="true" value=""/><entry key="file_store_id" type="xstring" isnull="true" value=""/></config>
</config>
"""


def csv_reader_settings() -> str:
    model = f"""<config key="model">
<config key="settings">
<config key="file_selection">
<config key="file_system_chooser__Internals">
<entry key="has_fs_port" type="xboolean" value="false"/>
<entry key="convenience_fs_category" type="xstring" value="LOCAL"/>
<entry key="connected_fs" type="xboolean" value="true"/>
</config>
<config key="path">
<entry key="location_present" type="xboolean" value="true"/>
<entry key="file_system_type" type="xstring" value="LOCAL"/>
<entry key="file_system_specifier" type="xstring" value=""/>
<entry key="path" type="xstring" value="{x(str(CSV_PATH))}"/>
</config>
<config key="filter_mode">
<entry key="filter_mode" type="xstring" value="FILE"/>
<entry key="include_subfolders" type="xboolean" value="false"/>
<config key="filter_options">
<entry key="filter_files_extension" type="xboolean" value="false"/>
<entry key="files_extension_expression" type="xstring" value=""/>
<entry key="files_extension_case_sensitive" type="xboolean" value="false"/>
<entry key="filter_files_name" type="xboolean" value="false"/>
<entry key="files_name_expression" type="xstring" value="*"/>
<entry key="files_name_case_sensitive" type="xboolean" value="false"/>
<entry key="files_name_filter_type" type="xstring" value="WILDCARD"/>
<entry key="include_hidden_files" type="xboolean" value="false"/>
<entry key="include_special_files" type="xboolean" value="true"/>
<entry key="filter_folders_name" type="xboolean" value="false"/>
<entry key="folders_name_expression" type="xstring" value="*"/>
<entry key="folders_name_case_sensitive" type="xboolean" value="false"/>
<entry key="folders_name_filter_type" type="xstring" value="WILDCARD"/>
<entry key="include_hidden_folders" type="xboolean" value="false"/>
<entry key="follow_links" type="xboolean" value="true"/>
</config>
</config>
</config>
<entry key="has_column_header" type="xboolean" value="true"/>
<entry key="has_row_id" type="xboolean" value="false"/>
<entry key="support_short_data_rows" type="xboolean" value="false"/>
<entry key="skip_empty_data_rows" type="xboolean" value="false"/>
<entry key="prepend_file_idx_to_row_id" type="xboolean" value="false"/>
<entry key="comment_char" type="xstring" value="#"/>
<entry key="column_delimiter" type="xstring" value=","/>
<entry key="quote_char" type="xstring" value="&quot;"/>
<entry key="quote_escape_char" type="xstring" value="&quot;"/>
<entry key="use_line_break_row_delimiter" type="xboolean" value="true"/>
<entry key="row_delimiter" type="xstring" value="%%00013%%00010"/>
<entry key="autodetect_buffer_size" type="xint" value="1048576"/>
</config>
<config key="advanced_settings">
<entry key="spec_merge_mode_Internals" type="xstring" value="UNION"/>
<entry key="fail_on_differing_specs" type="xboolean" value="true"/>
<entry key="append_path_column_Internals" type="xboolean" value="false"/>
<entry key="path_column_name_Internals" type="xstring" value="Path"/>
<entry key="limit_data_rows_scanned" type="xboolean" value="true"/>
<entry key="max_data_rows_scanned" type="xlong" value="10000"/>
<entry key="save_table_spec_config_Internals" type="xboolean" value="false"/>
<entry key="check_table_spec" type="xboolean" value="false"/>
<entry key="limit_memory_per_column" type="xboolean" value="true"/>
<entry key="maximum_number_of_columns" type="xint" value="8192"/>
<entry key="quote_option" type="xstring" value="REMOVE_QUOTES_AND_TRIM"/>
<entry key="replace_empty_quotes_with_missing" type="xboolean" value="true"/>
<entry key="no_row_delimiters_in_quotes" type="xboolean" value="false"/>
<entry key="min_chunk_size_in_bytes" type="xlong" value="67108864"/>
<entry key="max_num_chunks_per_file" type="xint" value="4"/>
<entry key="thousands_separator" type="xstring" value="%%00000"/>
<entry key="decimal_separator" type="xstring" value="."/>
</config>
<config key="limit_rows">
<entry key="skip_lines" type="xboolean" value="false"/>
<entry key="number_of_lines_to_skip" type="xlong" value="1"/>
<entry key="skip_data_rows" type="xboolean" value="false"/>
<entry key="number_of_rows_to_skip" type="xlong" value="1"/>
<entry key="limit_data_rows" type="xboolean" value="false"/>
<entry key="max_rows" type="xlong" value="50"/>
</config>
<config key="encoding"><entry key="charset" type="xstring" value="UTF-8"/></config>
</config>"""
    return base_node_settings(
        model,
        "Le CSV consolidado gerado pela limpeza",
        "org.knime.base.node.io.filehandling.csv.reader.CSVTableReaderNodeFactory",
        "CSV Reader",
    )


def rule_engine_settings(rules: list[str], new_column: str, annotation: str) -> str:
    rules_xml = "\n".join(f'<entry key="{i}" type="xstring" value="{x(rule)}"/>' for i, rule in enumerate(rules))
    model = f"""<config key="model">
<config key="rules"><entry key="array-size" type="xint" value="{len(rules)}"/>{rules_xml}</config>
<entry key="new-column-name" type="xstring" value="{x(new_column)}"/>
<entry key="replace-column-name" type="xstring" value=""/>
<entry key="append-column" type="xboolean" value="true"/>
<entry key="disallowLongOutputForCompatibility" type="xboolean" value="true"/>
</config>"""
    return base_node_settings(model, annotation, "org.knime.base.node.rules.engine.RuleEngineNodeFactory", "Rule Engine", "org.knime.jsnippets")


def groupby_settings(group_col: str, annotation: str, method: str = "Mean") -> str:
    model = f"""<config key="model">
<config key="grouByColumns">
<config key="InclList"><entry key="array-size" type="xint" value="1"/><entry key="0" type="xstring" value="{x(group_col)}"/></config>
<config key="ExclList"><entry key="array-size" type="xint" value="0"/></config>
<entry key="keep_all_columns_selected" type="xboolean" value="false"/>
</config>
<entry key="maxNoneNumericalVals" type="xint" value="10000"/>
<entry key="enableHilite" type="xboolean" value="false"/>
<entry key="sortInMemory" type="xboolean" value="false"/>
<config key="aggregationColumn">
<config key="columnNames"><entry key="array-size" type="xint" value="2"/><entry key="0" type="xstring" value="MEDIA_TOTAL"/><entry key="1" type="xstring" value="MEDIA_TOTAL"/></config>
<config key="columnTypes">
<entry key="array-size" type="xint" value="2"/>
<config key="0"><entry key="cell_class" type="xstring" value="org.knime.core.data.def.DoubleCell"/><entry key="is_null" type="xboolean" value="false"/></config>
<config key="1"><entry key="cell_class" type="xstring" value="org.knime.core.data.def.DoubleCell"/><entry key="is_null" type="xboolean" value="false"/></config>
</config>
<config key="aggregationMethod"><entry key="array-size" type="xint" value="2"/><entry key="0" type="xstring" value="{method}"/><entry key="1" type="xstring" value="Count"/></config>
<config key="inclMissingVals"><entry key="array-size" type="xint" value="2"/><entry key="0" type="xboolean" value="false"/><entry key="1" type="xboolean" value="false"/></config>
</config>
<config key="aggregationOperatorSettings"/>
<config key="patternAggregators"/>
<config key="dataTypeAggregators"/>
<entry key="columnNamePolicy" type="xstring" value="Aggregation method (column name)"/>
<entry key="retainOrder" type="xboolean" value="false"/>
<entry key="inMemory" type="xboolean" value="false"/>
<entry key="valueDelimiter" type="xstring" value=", "/>
<entry key="nodeVersion" type="xint" value="0"/>
<entry key="typeMatch" type="xbyte" value="1"/>
</config>"""
    return base_node_settings(model, annotation, "org.knime.base.node.preproc.groupby.GroupByNodeFactory", "GroupBy")


def column_filter_settings(included: list[str]) -> str:
    inc = "\n".join(f'<entry key="{i}" type="xstring" value="{x(col)}"/>' for i, col in enumerate(included))
    model = f"""<config key="model">
<config key="column-filter">
<entry key="filter-type" type="xstring" value="STANDARD"/>
<config key="included_names"><entry key="array-size" type="xint" value="{len(included)}"/>{inc}</config>
<config key="excluded_names"><entry key="array-size" type="xint" value="0"/></config>
<entry key="enforce_option" type="xstring" value="EnforceInclusion"/>
<config key="name_pattern"><entry key="pattern" type="xstring" value=""/><entry key="type" type="xstring" value="Wildcard"/><entry key="caseSensitive" type="xboolean" value="true"/><entry key="excludeMatching" type="xboolean" value="false"/></config>
<config key="datatype"><config key="typelist"/></config>
</config>
</config>"""
    return base_node_settings(model, "Mantem apenas variaveis da arvore e alvo", "org.knime.base.node.preproc.filter.column.DataColumnSpecFilterNodeFactory", "Column Filter")


def partition_settings() -> str:
    model = """<config key="model">
<entry key="method" type="xstring" value="Relative"/>
<entry key="samplingMethod" type="xstring" value="Random"/>
<entry key="fraction" type="xdouble" value="0.8"/>
<entry key="count" type="xint" value="100"/>
<entry key="random_seed" type="xstring" value="42"/>
<entry key="class_column" type="xstring" value="ALTO_DESEMPENHO_LABEL"/>
</config>"""
    text = base_node_settings(model, "80% treino / 20% teste", "org.knime.base.node.preproc.partition.PartitionNodeFactory", "Partitioning")
    return text.replace(
        '<config key="ports">\n<config key="port_1"><entry key="index" type="xint" value="1"/><entry key="port_dir_location" type="xstring" isnull="true" value=""/></config>\n</config>',
        '<config key="ports">\n<config key="port_1"><entry key="index" type="xint" value="1"/><entry key="port_dir_location" type="xstring" isnull="true" value=""/></config>\n<config key="port_2"><entry key="index" type="xint" value="2"/><entry key="port_dir_location" type="xstring" isnull="true" value=""/></config>\n</config>',
    )


def decision_tree_settings() -> str:
    return decision_tree_settings_for("ALTO_DESEMPENHO_LABEL", "Treina arvore KNIME para alto desempenho")


def decision_tree_settings_for(target_column: str, annotation: str) -> str:
    model = """<config key="model">
<entry key="classifyColumn" type="xstring" value="__TARGET__"/>
<entry key="numverRecordsToView" type="xint" value="10000"/>
<entry key="minNumberRecordsPerNode" type="xint" value="1000"/>
<entry key="pruningMethod" type="xstring" value="No pruning"/>
<entry key="enableReducedErrorPruning" type="xboolean" value="false"/>
<entry key="splitQualityMeasure" type="xstring" value="Gini index"/>
<entry key="splitAverage" type="xboolean" value="true"/>
<entry key="numProcessors" type="xint" value="4"/>
<entry key="maxNumNominalValues" type="xint" value="10"/>
<entry key="binaryNominalSplit" type="xboolean" value="false"/>
<entry key="FilterNominalValuesFromParent" type="xboolean" value="false"/>
<entry key="skipColumnsWithoutDomain" type="xboolean" value="false"/>
<entry key="CFG_NOTRUECHILD" type="xstring" value="returnLastPrediction"/>
<entry key="CFG_MISSINGSTRATEGY" type="xstring" value="lastPrediction"/>
<entry key="useFirstSplitColumn" type="xboolean" value="false"/>
<entry key="firstSplitColumn" type="xstring" value="ATRASO_ESCOLAR"/>
</config>""".replace("__TARGET__", x(target_column))
    return base_node_settings(model, annotation, "org.knime.base.node.mine.decisiontree2.learner2.DecisionTreeLearnerNodeFactory3", "Decision Tree Learner")


def decision_tree_view_settings() -> str:
    model = """<config key="model">
<entry key="imageFormat" type="xstring" value="SVG"/>
</config>"""
    return base_node_settings(model, "Visualizacao navegavel nativa da arvore", "org.knime.base.views.node.decisiontree.DecisionTreeViewNodeFactory", "Decision Tree View", "org.knime.base.views")


def logistic_regression_settings() -> str:
    cols_xml = "\n".join(f'<entry key="{i}" type="xstring" value="{x(col)}"/>' for i, col in enumerate(LOGREG_FEATURE_COLUMNS))
    model = f"""<config key="model">
<entry key="target" type="xstring" value="ALTO_DESEMPENHO_LABEL"/>
<config key="included_columns">
<entry key="array-size" type="xint" value="{len(LOGREG_FEATURE_COLUMNS)}"/>
{cols_xml}
</config>
<entry key="included_columns_use_all" type="xboolean" value="false"/>
<entry key="sort_target_categories" type="xboolean" value="true"/>
<entry key="sort_includes_categories" type="xboolean" value="true"/>
</config>"""
    text = base_node_settings(
        model,
        "Treina regressao logistica nativa",
        "org.knime.base.node.mine.regression.logistic.learner.LogRegLearnerNodeFactory",
        "Logistic Regression Learner",
    )
    return text.replace(
        '<config key="ports">\n<config key="port_1"><entry key="index" type="xint" value="1"/><entry key="port_dir_location" type="xstring" isnull="true" value=""/></config>\n</config>',
        '<config key="ports">\n<config key="port_1"><entry key="index" type="xint" value="1"/><entry key="port_dir_location" type="xstring" isnull="true" value=""/></config>\n<config key="port_2"><entry key="index" type="xint" value="2"/><entry key="port_dir_location" type="xstring" isnull="true" value=""/></config>\n</config>',
    )


def logistic_predictor_settings() -> str:
    model = """<config key="model">
<entry key="include_probabilites" type="xboolean" value="true"/>
</config>"""
    return base_node_settings(
        model,
        "Prediz classes pela regressao logistica",
        "org.knime.base.node.mine.regression.logistic.predict.GeneralRegressionPredictorNodeFactory",
        "Logistic Regression Predictor",
    )


def project_xml() -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<projectDescription>
	<name>{WORKFLOW_NAME}</name>
	<comment></comment>
	<projects/>
	<buildSpec/>
	<natures><nature>org.knime.workbench.ui.KNIMEProjectNature</nature></natures>
</projectDescription>
"""


def readme_import() -> str:
    return f"""# ENEM 2019 Data Mining - KNIME Native Workflow

Este pacote usa apenas nos nativos do KNIME. Ele nao chama scripts Python.

## Entrada

O workflow le:

```text
{CSV_PATH}
```

## Fluxo

- `CSV Reader`: importa o CSV consolidado.
- `Rule Engine`: cria flags/grupos de KPI.
- `GroupBy`: calcula medias e contagens por grupo.
- `Column Filter`: seleciona variaveis do modelo.
- `Partitioning`: separa treino/teste.
- `Decision Tree Learner`: treina a arvore no KNIME.
- `Decision Tree View`: abre a arvore navegavel dentro do KNIME.
- `Logistic Regression Learner`: treina a regressao logistica no KNIME.
- `Logistic Regression Predictor`: gera a classe prevista pela regressao.
- Segundo `Decision Tree Learner/View`: cria e abre a arvore substituta da regressao logistica.

## Limitacao objetiva

Este workflow nativo parte do CSV consolidado `enem_2019_filtrado_reduzido_final.csv`.
A limpeza pesada da base bruta e o feature engineering completo ainda estao
materializados nesse CSV de entrada. Os KPIs e a arvore navegavel sao executados
com nos KNIME nativos.
"""


def build() -> None:
    if WORKFLOW_DIR.exists():
        shutil.rmtree(WORKFLOW_DIR)
    WORKFLOW_DIR.mkdir(parents=True)
    (WORKFLOW_DIR / ".artifacts").mkdir()

    node_files = {
        "CSV Reader (#1)": csv_reader_settings(),
        "KPI Has Computer (#2)": rule_engine_settings(
            ['$QTD_COMPUTADORES$ > 0 => "com_computador"', 'TRUE => "sem_computador"'],
            "KPI_COMPUTADOR",
            "Flag de computador em casa",
        ),
        "KPI Has Internet (#3)": rule_engine_settings(
            ['$Q025$ = "B" => "com_internet"', 'TRUE => "sem_internet"'],
            "KPI_INTERNET",
            "Flag de internet em casa via Q025",
        ),
        "KPI Vulnerability Group (#4)": rule_engine_settings(
            ['$SCORE_DESVANTAGEM_EMPILHADA$ = 0 => "sem_vulnerabilidade"', '$SCORE_DESVANTAGEM_EMPILHADA$ >= 4 => "alta_vulnerabilidade"', 'TRUE => "vulnerabilidade_intermediaria"'],
            "KPI_VULNERABILIDADE",
            "Grupo de vulnerabilidade",
        ),
        "KPI Low Income Performance (#5)": rule_engine_settings(
            ['$RENDA_FAMILIAR_PER_CAPITA$ <= 178.2143 AND $MEDIA_TOTAL$ >= 700 => "baixa_renda_alto_desempenho"', '$RENDA_FAMILIAR_PER_CAPITA$ <= 178.2143 => "baixa_renda_demais"', 'TRUE => "fora_baixa_renda"'],
            "KPI_BAIXA_RENDA",
            "Grupo baixa renda e alto desempenho",
        ),
        "Tree Target Label (#6)": rule_engine_settings(
            ['$ALTO_DESEMPENHO$ = 1 => "alto_desempenho"', 'TRUE => "baixo_desempenho"'],
            "ALTO_DESEMPENHO_LABEL",
            "Alvo nominal para Decision Tree Learner",
        ),
        "KPI Computer Means (#7)": groupby_settings("KPI_COMPUTADOR", "Media e contagem por computador"),
        "KPI Internet Means (#8)": groupby_settings("KPI_INTERNET", "Media e contagem por internet"),
        "KPI Vulnerability Means (#9)": groupby_settings("KPI_VULNERABILIDADE", "Media e contagem por vulnerabilidade"),
        "KPI Low Income Counts (#10)": groupby_settings("KPI_BAIXA_RENDA", "Media e contagem por baixa renda"),
        "Tree Columns (#11)": column_filter_settings(FEATURE_COLUMNS),
        "Partitioning (#12)": partition_settings(),
        "Decision Tree Learner (#13)": decision_tree_settings(),
        "Decision Tree View (#14)": decision_tree_view_settings(),
        "Logistic Regression Learner (#15)": logistic_regression_settings(),
        "Logistic Regression Predictor (#16)": logistic_predictor_settings(),
        "Logistic Surrogate Columns (#17)": column_filter_settings(LOGREG_FEATURE_COLUMNS + [LOGREG_PREDICTION_COLUMN]),
        "Logistic Regression Tree Learner (#18)": decision_tree_settings_for(
            LOGREG_PREDICTION_COLUMN,
            "Arvore substituta para predicao da regressao logistica",
        ),
        "Logistic Regression Tree View (#19)": decision_tree_view_settings(),
    }

    for dirname, settings in node_files.items():
        node_dir = WORKFLOW_DIR / dirname
        node_dir.mkdir()
        (node_dir / "settings.xml").write_text(settings, encoding="utf-8")

    files = {
        "workflow.knime": workflow_xml(),
        ".project": project_xml(),
        ".savedWithData": "Do not delete this file!\nThis file serves to indicate that the workflow was written as part of the usual save routine (not exported).\n",
        "workflow-metadata.xml": """<?xml version="1.0" encoding="UTF-8"?><workflow-metadata content-type="text/plain" xmlns="http://www.knime.org/core/node/workflow/metadata/v1.0"><last-modified>2026-05-12T00:00:00.000-03:00</last-modified><description>Workflow nativo KNIME para KPIs e arvore navegavel do ENEM 2019.</description><tags><tag>enem</tag><tag>knime native</tag><tag>decision tree</tag></tags></workflow-metadata>\n""",
        "workflowset.meta": """<?xml version="1.0" encoding="UTF-8"?><KNIMEMetaInfo nrOfElements="1" xmlns="http://www.knime.org/2.9/metainfo"><element form="multiline" name="Comments" read-only="false">Workflow nativo KNIME para KPIs e arvore navegavel do ENEM 2019.</element></KNIMEMetaInfo>\n""",
        "README_IMPORT.md": readme_import(),
        ".artifacts/workflow-configuration.json": "{}\n",
        ".artifacts/workflow-configuration-representation.json": "{}\n",
    }
    for relative, content in files.items():
        (WORKFLOW_DIR / relative).write_text(content, encoding="utf-8")

    if ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()
    with zipfile.ZipFile(ARCHIVE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(WORKFLOW_DIR.rglob("*")):
            archive.write(path, path.relative_to(ROOT))
    print(f"Created native KNIME workflow: {ARCHIVE_PATH}")


if __name__ == "__main__":
    build()
