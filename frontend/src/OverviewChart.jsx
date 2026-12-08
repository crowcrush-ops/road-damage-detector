import React from 'react'
import {BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer} from 'recharts'

export default function OverviewChart({data}) {
  return <ResponsiveContainer width="100%" height={260}>
    <BarChart data={data}>
      <XAxis dataKey="name"/>
      <YAxis allowDecimals={false}/>
      <Tooltip/>
      <Bar dataKey="value" fill="#2563eb" radius={[4,4,0,0]}/>
    </BarChart>
  </ResponsiveContainer>
}
