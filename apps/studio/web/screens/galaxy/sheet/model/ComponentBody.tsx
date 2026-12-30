// The content of an unfolded component, under four captions: geometry, traits, light and physics. A
// caption without content is left out (see sectionsOf).
import { Children, type ReactNode } from 'react';
import { unmoved } from '@/entities/galaxy/moves';
import type { PartInfo } from '@/entities/galaxy/parts';
import { memberOf, optionAbout, optionTitle, propertiesOf } from '@/entities/library/schema';
import { ownedBy } from '@/entities/parameter/owners';
import { paramText } from '@/entities/parameter/text';
import { OptionRow } from '@/features/options/OptionRow';
import { significant } from '@/shared/lib/format';
import type { Options, Path } from '@/shared/lib/options';
import { TextInput } from '@/shared/ui/field/TextInput';
import { Row } from '@/shared/ui/sheet/Row';
import { useGalaxySheet } from '../context';
import { AddPart } from './AddPart';
import styles from './ComponentBody.module.css';
import { Bands, EmissionLines } from './Emission';
import { PartOptions } from './Member';
import { ParamRows } from './ParamRows';
import { Adds, PartItem, ItemPart } from './PartItem';
import { PartSetting } from './PartSetting';
import { Rings } from './Rings';
import { sectionsOf, type Sections } from './sections';
import { SelfAbsorption } from './SelfAbsorption';
import { Trait, Traits } from './Traits';
import { BY_DEFAULT, frameWords, itemsWords, keysOf, optionsWords } from './words';

interface ComponentProps {
  component: Options;
  path: Path;
}

type SectionProps<S extends keyof Sections> = ComponentProps & { has: Sections[S] };

export function ComponentBody({ component, path }: ComponentProps) {
  const galaxy = useGalaxySheet();
  const { geometry, traits, light, physics } = sectionsOf(component, path, galaxy);
  const props = { component, path };
  return (
    <>
      <Geometry {...props} has={geometry} />
      <TraitsSection {...props} has={traits} />
      <Light {...props} has={light} density={traits.find(({ option }) => option === 'rptraits')} />
      <Physics {...props} has={physics} />
    </>
  );
}

// The content under one caption; nothing if there is no content
function Section({
  title,
  adds,
  children,
}: {
  title: string;
  // The buttons at the foot that add parts
  adds?: ReactNode[];
  children: ReactNode;
}) {
  const hasAdds = adds !== undefined && adds.length > 0;
  if (Children.toArray(children).length === 0 && !hasAdds) return null;
  return (
    <section className={styles.section} aria-label={title}>
      <div className={styles.caption}>{title}</div>
      {children}
      {hasAdds && <Adds>{adds}</Adds>}
    </section>
  );
}

const isGiven = (component: Options, { option }: PartInfo) => {
  const value = component[option];
  return Array.isArray(value) ? value.length > 0 : value !== undefined && value !== null;
};

function Geometry({ component, path, has }: SectionProps<'geometry'>) {
  const { defs } = useGalaxySheet();
  const rings = has.rings && (
    <Rings
      component={component}
      path={path}
      option={has.rings.option}
      title={has.rings.title}
      options={has.ringOptions}
    />
  );
  return (
    <Section title="Geometry">
      {has.rings?.isPart && rings}
      {has.extent.map((key) => (
        <ExtentRow key={key} component={component} path={path} option={key} />
      ))}
      {has.frame.length > 0 && <Frame path={path} has={has} />}
      {!has.rings?.isPart && rings}
      {has.parts.map((part) =>
        part.family === null ? (
          <PartSetting key={part.option} part={part} path={[...path, part.option]} />
        ) : (
          <Shape key={part.option} component={component} path={path} part={part} />
        ),
      )}
      {has.others.length > 0 && (
        <PartItem
          id="others"
          title="More options"
          keys={has.others.join(' · ')}
          summary={optionsWords(defs, 'component', component, has.others).join(', ') || BY_DEFAULT}
        >
          <PartOptions family="component" path={path} keys={has.others} />
        </PartItem>
      )}
    </Section>
  );
}

// The row of a length of a component. If the scale of the galaxy is known, the length in kpc is
// written under it.
function ExtentRow({ component, path, option }: ComponentProps & { option: string }) {
  const { defs, set, kpcPerArcsec } = useGalaxySheet();
  const value = component[option];
  const own = [...path, option];
  return (
    <OptionRow
      name={option}
      node={propertiesOf(memberOf(defs, 'component', component.type))[option]}
      value={value}
      path={own}
      note={
        typeof value === 'number' &&
        kpcPerArcsec !== null &&
        `${significant(value * kpcPerArcsec, 3)} kpc`
      }
      onChange={(next) => set(own, next, unmoved)}
    />
  );
}

function Frame({ path, has }: { path: Path; has: Sections['geometry'] }) {
  const galaxy = useGalaxySheet();
  return (
    <PartItem
      id="frame"
      title="Frame"
      about="Its centre, orientation and systemic velocity, and its other parameters of its own"
      summary={frameWords(galaxy, has.frame)}
      values={has.frame.map((param) => paramText(param, galaxy)).join(' · ')}
    >
      <ParamRows params={has.frame} />
      <PartOptions family="component" path={path} keys={has.frameOptions} />
    </PartItem>
  );
}

// A part of the geometry that has a type, e.g. the light profile of a spheroid
function Shape({ component, path, part }: ComponentProps & { part: PartInfo }) {
  const { defs, set } = useGalaxySheet();
  const own = [...path, part.option];
  const isThere = isGiven(component, part);
  return (
    <PartItem
      id={part.option}
      title={part.title}
      about={part.description}
      keys={keysOf(part.title, [part.option])}
      path={own}
      summary={isThere ? itemsWords(defs, part, component) : 'none'}
      add={!isThere && <AddPart part={part} path={own} />}
    >
      {isThere && (
        <ItemPart>
          <Trait
            part={part}
            path={own}
            onRemove={part.optional ? () => set(own, undefined) : undefined}
          />
        </ItemPart>
      )}
    </PartItem>
  );
}

function TraitsSection({ component, path, has }: SectionProps<'traits'>) {
  const isShown = (part: PartInfo) => isGiven(component, part) || !part.optional;
  return (
    <Section
      title="Traits"
      adds={has
        .filter((part) => !isShown(part))
        .map((part) => (
          <AddPart key={part.option} part={part} path={[...path, part.option]} />
        ))}
    >
      {has.filter(isShown).map((part) => (
        <Traits key={part.option} id={part.option} part={part} base={path} />
      ))}
    </Section>
  );
}

function Light({
  component,
  path,
  has,
  density,
}: SectionProps<'light'> & { density: PartInfo | undefined }) {
  const { types } = useGalaxySheet();
  const isDust = types[String(component.type)]?.role === 'dust';
  return (
    <Section title={isDust ? 'Dust' : 'Light'}>
      {has.params.length > 0 && <ParamRows params={has.params} />}
      {has.parts.map((part) => {
        const own = [...path, part.option];
        switch (part.option) {
          case 'lines':
          case 'bands':
            return (
              <Emission
                key={part.option}
                part={part}
                component={component}
                path={path}
                options={has.options}
              />
            );
          case 'self_absorption':
            return (
              <SelfAbsorption
                key={part.option}
                part={part}
                density={density}
                component={component}
                path={own}
              />
            );
          default:
            return <PartSetting key={part.option} part={part} path={own} />;
        }
      })}
    </Section>
  );
}

// The lines or the bands of a component, the ratios of their fluxes, and the unit of the light
function Emission({
  part,
  component,
  path,
  options,
}: ComponentProps & { part: PartInfo; options: string[] }) {
  const { project, params, set } = useGalaxySheet();
  const own = [...path, part.option];
  const given = {
    value: component[part.option],
    onChange: (next: unknown) => set(own, next),
  };
  return (
    <>
      <Row
        label={part.title}
        about={optionAbout(part, part.option)}
        control={
          part.option === 'lines' ? (
            <EmissionLines {...given} />
          ) : (
            <Bands project={project} {...given} />
          )
        }
      />
      <ParamRows params={ownedBy(params, own)} />
      {options.map((key) => (
        <UnitRow key={key} component={component} path={path} option={key} />
      ))}
    </>
  );
}

function UnitRow({ component, path, option }: ComponentProps & { option: string }) {
  const { defs, set } = useGalaxySheet();
  const node = propertiesOf(memberOf(defs, 'component', component.type))[option];
  const value = component[option];
  const title = optionTitle(node, option);
  return (
    <Row
      label={title}
      about={optionAbout(node, option)}
      control={
        <TextInput
          value={typeof value === 'string' ? value : ''}
          placeholder="of the data"
          label={title}
          onChange={(text) => set([...path, option], text || undefined, unmoved)}
        />
      }
    />
  );
}

function Physics({ component, path, has: { motion, parts, hasFluid } }: SectionProps<'physics'>) {
  const isMoving = motion.params.length + motion.options.length + motion.parts.length > 0;
  return (
    <Section title="Physics">
      {isMoving && <Motion component={component} path={path} has={motion} />}
      {parts.map((part) => (
        <PartSetting key={part.option} part={part} path={[...path, part.option]} />
      ))}
      {hasFluid && <FluidRow component={component} path={path} />}
    </Section>
  );
}

function Motion({
  component,
  path,
  has: { params, options, parts },
}: ComponentProps & { has: Sections['physics']['motion'] }) {
  const galaxy = useGalaxySheet();
  const { defs } = galaxy;
  const all = [
    ...parts.flatMap((part) => ownedBy(galaxy.params, [...path, part.option])),
    ...params,
  ];
  return (
    <PartItem
      id="motion"
      title="Motion"
      about="How it moves (e.g. by the Jeans equations): the parameters and the options of its motion"
      summary={
        [
          ...parts
            .filter((part) => isGiven(component, part))
            .map((part) => itemsWords(defs, part, component)),
          ...optionsWords(defs, 'component', component, options),
        ].join(', ') || BY_DEFAULT
      }
      values={all.map((param) => paramText(param, galaxy)).join(' · ')}
    >
      {parts.map((part) => (
        <PartSetting key={part.option} part={part} path={[...path, part.option]} />
      ))}
      <ParamRows params={params} />
      <PartOptions family="component" path={path} keys={options} />
    </PartItem>
  );
}

// The gas disks of the mass whose densities the pressure support of a disk uses
function FluidRow({ component, path }: ComponentProps) {
  const { defs, set } = useGalaxySheet();
  const own = [...path, 'fluid'];
  return (
    <OptionRow
      name="fluid"
      node={propertiesOf(memberOf(defs, 'component', component.type)).fluid}
      value={component.fluid}
      path={own}
      names={{ none: 'The disks that follow it' }}
      onChange={(next) => set(own, next, unmoved)}
    />
  );
}
